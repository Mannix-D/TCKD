import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


from tqdm import tqdm

from torch.utils.tensorboard import SummaryWriter
# import pdb
from utils.utils import *
from pytorch_pretrained_bert import BertAdam
from models import get_model
from data.helpers_IEMO import get_data_loaders
from utils.logger import create_logger
import math


def get_args(parser):
    parser.add_argument('--dataset', default="IEMOCAP", type=str, choices=["CREMAD", "IEMOCAP"])
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument("--data_path", type=str, default='/data/users/Trian_datasets/Affections/IEMOCAP')
    parser.add_argument("--bert_model", type=str, default="./bert-base-uncased")#
    parser.add_argument('--LOAD_SIZE', default=256, type=int)
    parser.add_argument('--FiNE_SIZE', default=224, type=int)
    parser.add_argument('--model', default='TCKD_AVT', type=str, choices=["TCKD_AVT", 'latefusion', 'tmc'])
    parser.add_argument("--glove_path", type=str, default="./datasets/glove_embeds/glove.840B.300d.txt")
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=24)
    parser.add_argument("--n_classes", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden_sz", type=int, default=768)
    parser.add_argument("--lr_factor", type=float, default=0.5)
    parser.add_argument("--lr_patience", type=int, default=2)
    parser.add_argument("--max_epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--name", type=str, default="nameless")
    parser.add_argument("--savedir", type=str, default="/path/to/save_dir/")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--task", type=str, default="IEMOCAP", choices= ["CREMAD", "IEMOCAP"])
    parser.add_argument("--task_type", type=str, default="classification")
    parser.add_argument("--warmup", type=float, default=0.1)
    parser.add_argument("--weight_classes", type=int, default=1)
    parser.add_argument("--fusion", type=str, default="concat", choices=["concat", "sum"])
    # 训练相关参数
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--noise_type", type=str, default="Gaussian")
    parser.add_argument("--n_workers", type=int, default=4)
    parser.add_argument("--fps", type=int, default=2)
    parser.add_argument("--Temp", type=float, default=1)
    parser.add_argument("--beta", type=float, default=0.5)  

def get_criterion(args):
    if args.task_type == "multilabel":
        if args.weight_classes:
            freqs = [args.label_freqs[l] for l in args.labels]
            label_weights = (torch.FloatTensor(freqs) / args.train_data_len) ** -1
            criterion = nn.BCEWithLogitsLoss(pos_weight=label_weights.cuda())
        else:
            criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.CrossEntropyLoss()

    return criterion

def get_optimizer(model, args):
    if args.model in ["bert", "concatbert", "mmbt"]:
        total_steps = (
            args.train_data_len
            / args.batch_sz
            / args.gradient_accumulation_steps
            * args.max_epochs
        )
        param_optimizer = list(model.named_parameters())
        no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {"params": [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
            {"params": [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], "weight_decay": 0.0,},
        ]
        optimizer = BertAdam(
            optimizer_grouped_parameters,
            lr=args.lr,
            warmup=args.warmup,
            t_total=total_steps,
        )
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr)

    return optimizer

def get_scheduler(optimizer, args):
    return optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, "max", patience=args.lr_patience, verbose=True, factor=args.lr_factor
    )

def model_forward(i_epoch, model, args, criterion, batch):
    txt, segment_t, mask_t, visual, audio, tgt, idx = batch
    txt, mask_t, segment_t, audio, visual, tgt = txt.cuda(), mask_t.cuda(), segment_t.cuda(), audio.cuda(),visual.cuda(), tgt.cuda()

   
    a_hidden, v_hidden, t_hidden, txt_logit = model(txt, mask_t, segment_t, audio,visual)
        # m3fusion_logits, audio_logits, visual_logits, txt_logits = model(txt, mask_t, segment_t, audio,visual)
    audio_logit, visual_logit = model.audio_out(a_hidden), model.visual_out(v_hidden)

    visual_loss = nn.CrossEntropyLoss()(visual_logit, tgt)
    audio_clf_loss = nn.CrossEntropyLoss()(audio_logit, tgt)
    txt_loss = nn.CrossEntropyLoss()(txt_logit, tgt)
    fusion_logit = (audio_logit + visual_logit + txt_logit) /3
    fusion_clf_loss = nn.CrossEntropyLoss()(fusion_logit, tgt)

    return fusion_logit, audio_clf_loss, visual_loss, txt_loss, audio_logit, txt_logit, visual_logit, tgt, a_hidden, v_hidden, t_hidden


def HY(y, num_classes):
    counts = np.bincount(y, minlength=num_classes)
    p = counts / float(len(y))
    p = np.maximum(p, 1e-15)  # 避免log(0)
    return -np.sum(p * np.log2(p))

def teacher_pruing(model, hints, val_loader, args, i_epoch, criterion):

    MI = {}
    a_features, v_features, t_features, tgts = [], [], [], []
  
    with torch.no_grad():
        for batch in val_loader:
            fusion_logits, audio_clf_loss, visual_loss, txt_loss, audio_logits, txt_logits, visual_logits, tgt, a, v, t = model_forward(i_epoch, model, args, criterion, batch)
            a_features.append(a)
            v_features.append(v)
            t_features.append(t)
            tgts.append(tgt.cpu().numpy())
        
        a_features = torch.cat(a_features, dim=0).cpu().numpy()
        v_features = torch.cat(v_features, dim=0).cpu().numpy()
        t_features = torch.cat(t_features, dim=0).cpu().numpy()
        tgts = [l for sl in tgts for l in sl]
     
        Hy = HY(tgts, args.n_classes)
    
  
        txt_mi = Hy - estimate_test_entropy(t_features, tgts, args.n_classes)
        audio_mi = Hy - estimate_test_entropy(a_features, tgts, args.n_classes)
        visual_mi = Hy - estimate_test_entropy(v_features, tgts, args.n_classes)
        MI['HY'] = Hy
        MI['txt'] = txt_mi
        MI['audio'] = audio_mi
        MI['visual'] = visual_mi

        return MI


def estimate_test_entropy(X, y, n_class):
 
    clf = LogisticRegression(max_iter=500, solver='lbfgs')
    clf.fit(X, y)
    prob = clf.predict_proba(X)
    ce = log_loss(y, prob, labels=list(range(n_class)))  # 自然底
    return ce
           


def model_eval(i_epoch, data, model, args, criterion, store_preds=False):
    model.eval()
    with torch.no_grad():
        losses, preds, tgts, preds_audio, preds_visual, preds_txt = [], [], [], [], [], []
        for batch in data:
            m3fusion_logits, audio_clf_loss, visual_loss, txt_loss, audio_logits, txt_logits, visual_logits, tgt, a, v, t = model_forward(i_epoch, model, args, criterion, batch)
            # m3fusion_logits, audio_clf_loss, visual_loss, txt_loss, audio_logits, txt_logits, visual_logits, tgt = model_forward(i_epoch, model, args, criterion, batch)
            loss = audio_clf_loss + visual_loss + txt_loss
            losses.append(loss.item())

        
            pred = torch.nn.functional.softmax(m3fusion_logits, dim=1).argmax(dim=1).cpu().detach().numpy()
            pred_audio = torch.nn.functional.softmax(audio_logits, dim=1).argmax(dim=1).cpu().detach().numpy()
            pred_txt = torch.nn.functional.softmax(txt_logits, dim=1).argmax(dim=1).cpu().detach().numpy()
            pred_visual = torch.nn.functional.softmax(visual_logits, dim=1).argmax(dim=1).cpu().detach().numpy()

            preds.append(pred)
            preds_audio.append(pred_audio)
            preds_visual.append(pred_visual)
            preds_txt.append(pred_txt)
            tgt = tgt.cpu().detach().numpy()
            tgts.append(tgt)

    metrics = {"loss": np.mean(losses)}
  
    tgts = [l for sl in tgts for l in sl]
    preds = [l for sl in preds for l in sl]
    preds_audio = [l for sl in preds_audio for l in sl]
    preds_visual = [l for sl in preds_visual for l in sl]
    preds_txt = [l for sl in preds_txt for l in sl]
    metrics["acc"] = accuracy_score(tgts, preds)
    metrics["acc_audio"] = accuracy_score(tgts, preds_audio)
    metrics["acc_visual"] = accuracy_score(tgts, preds_visual)
    metrics["acc_txt"] = accuracy_score(tgts, preds_txt)
    metrics["micro_f1"] = f1_score(tgts, preds, average="micro")
        


    return metrics


def soft_loss(st, target, args):

    st_log = nn.functional.log_softmax(st / args.Temp, dim=1)
    with torch.no_grad():
        target = nn.functional.softmax(target / args.Temp, dim=1)
    loss = nn.KLDivLoss(reduction='batchmean')(st_log, target) * (args.Temp ** 2)
   
    return loss




def train(args):

    set_seed(args.seed)
    args.savedir = os.path.join(args.savedir, args.name, 'logs')
    os.makedirs(args.savedir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(args.savedir, "tensorboard"))


    train_loader, val_loader, test_loaders = get_data_loaders(args)  
    model = get_model(args)

    criterion = get_criterion(args)
    optimizer = get_optimizer(model, args)
    scheduler = get_scheduler(optimizer, args)

    logger = create_logger("%s/logfile.log" % args.savedir, args)
    logger.info(model)
    model.cuda()


    torch.save(args, os.path.join(args.savedir, "args.pt"))

    start_epoch, global_step, n_no_improve, best_metric = 0, 0, 0, -np.inf
    
    if os.path.exists(os.path.join(args.savedir, "checkpoint.pt")):
        checkpoint = torch.load(os.path.join(args.savedir, "checkpoint.pt"))
        start_epoch = checkpoint["epoch"]
        n_no_improve = checkpoint["n_no_improve"]
        best_metric = checkpoint["best_metric"]
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])


    logger.info("Training..")


    for i_epoch in range(start_epoch, args.max_epochs):
        if i_epoch <= 3:
            hints = ['txt', 'audio', 'video']
            MI = teacher_pruing(model, hints, val_loader, args, i_epoch, criterion)
 
            modal_mi = {k: v for k, v in MI.items() if k in ('txt', 'audio', 'visual')}

            # 2) 按互信息从大到小排序 → 返回列表 
            sorted_modal = sorted(modal_mi.items(), key=lambda kv: kv[1], reverse=True)
        else:
            pass
            # 3) 取最高的模态作为老师
        teacher_mod, teacher_mi = sorted_modal[0]
        print(sorted_modal)
        train_losses = []
        model.train()
        optimizer.zero_grad()
        teacher_mod = 'audio'

        for batch in tqdm(train_loader, total=len(train_loader)):
            fusion_logit, audio_clf_loss, visual_loss, txt_loss, audio_logit, txt_logit, visual_logit, tgt, a_hidden, v_hidden, t_hidden = model_forward(i_epoch, model, args, criterion, batch)
            if teacher_mod == 'txt':
                # print("txt")
                loss = txt_loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()


                soft_losses = soft_loss(visual_logit, txt_logit, args)  + soft_loss(audio_logit,txt_logit, args)
               
# 
                loss2 = (1-args.beta) * soft_losses +( audio_clf_loss + visual_loss ) * args.beta

                loss2.backward()
                optimizer.step()
                optimizer.zero_grad()

            elif teacher_mod == 'audio':
                # print("audio")
                loss = audio_clf_loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                soft_losses = soft_loss(visual_logit, audio_logit, args) + soft_loss(txt_logit, audio_logit, args)
              
            
                loss2 = (1-args.beta) * soft_losses + (visual_loss + txt_loss) * args.beta

                loss2.backward()
                optimizer.step()
                optimizer.zero_grad()
            else:
                loss = visual_loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                soft_losses = soft_loss(audio_logit, visual_logit, args) + soft_loss(txt_logit, visual_logit, args)
             
                
                loss2 = (1-args.beta) *  soft_losses + (audio_clf_loss + txt_loss ) * args.beta
                loss2.backward()
                optimizer.step()
                optimizer.zero_grad()
 

            train_losses.append(loss.item())
       
            global_step += 1
     


        metrics = model_eval(i_epoch, val_loader, model, args, criterion)
        writer.add_scalar('Loss/train', np.mean(train_losses), i_epoch)
        writer.add_scalar('Accuracy/val', metrics["acc"], i_epoch)
        writer.add_scalar('Accuracy/val_audio', metrics["acc_audio"], i_epoch)
        writer.add_scalar('Accuracy/val_txt', metrics["acc_txt"], i_epoch)
        writer.add_scalar('MI_Hy', MI['HY'], i_epoch)
        writer.add_scalar('MI_txt', MI['txt'], i_epoch)
        writer.add_scalar('MI_audio', MI['audio'], i_epoch)
        writer.add_scalar('MI_visual', MI['visual'], i_epoch)
        logger.info("Train Loss: {:.4f}, epoch:{}".format(np.mean(train_losses), i_epoch+1))

        log_metrics("Val", metrics, args, logger)

        tuning_metric = (
            metrics["micro_f1"] if args.task_type == "multilabel" else metrics["acc"]
        )
        scheduler.step(tuning_metric)
        is_improvement = tuning_metric > best_metric
        if is_improvement:
            best_metric = tuning_metric
            n_no_improve = 0
        else:
            n_no_improve += 1

        save_checkpoint(
            {
                "epoch": i_epoch + 1,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "n_no_improve": n_no_improve,
                "best_metric": best_metric,
            },
            is_improvement,
            args.savedir,
        )

    writer.close()
    load_checkpoint(model, os.path.join(args.savedir, "model_best.pt"))
    model.eval()
    # for test_name, test_loader in test_loaders.items():
    test_metrics = model_eval(
            np.inf, test_loaders, model, args, criterion, store_preds=True
        )
    log_metrics(f"Test:", test_metrics, args, logger)



def cli_main():
    parser = argparse.ArgumentParser(description="Train Models")
    get_args(parser)
    args, remaining_args = parser.parse_known_args()
    assert remaining_args == [], remaining_args
    train(args)


if __name__ == "__main__":
    cli_main()
