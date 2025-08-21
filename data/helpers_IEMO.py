#!/usr/bin/env python3
#
# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import functools
import json
import os
from collections import Counter

import torch
import torchvision.transforms as transforms
from pytorch_pretrained_bert import BertTokenizer
from torch.utils.data import DataLoader

from data.dataset_AFFECTION import IEMODataset, AddGaussianNoise, AddSaltPepperNoise
from data.vocab import Vocab


def get_transforms():
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

def get_GaussianNoisetransforms(rgb_severity):
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomApply([AddGaussianNoise(amplitude=rgb_severity * 10)], p=0.5),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225],
            ),
        ]
    )

def get_SaltNoisetransforms(rgb_severity):
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomApply([AddSaltPepperNoise(density=0.1, p=rgb_severity/10)], p=0.5),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225],
            ),
        ]
    )


def get_labels_and_frequencies(path):
    label_freqs = Counter()
    data_labels = [json.loads(line)["label"] for line in open(path)]
    if type(data_labels[0]) == list:
        for label_row in data_labels:
            label_freqs.update(label_row)
    else:
        label_freqs.update(data_labels)

    return list(label_freqs.keys()), label_freqs


def get_glove_words(path):
    word_list = []
    for line in open(path):
        w, _ = line.split(" ", 1)
        word_list.append(w)
    return word_list


def get_vocab(args):
    vocab = Vocab()
    if args.model in ["IB_AVT","IB_AVT_B", "IB_AVT_MLU","IB_AVT_MMpareto","latefusion","mutual"]:
        bert_tokenizer = BertTokenizer.from_pretrained(
            args.bert_model, do_lower_case=True
        )
        vocab.stoi = bert_tokenizer.vocab
        vocab.itos = bert_tokenizer.ids_to_tokens
        vocab.vocab_sz = len(vocab.itos)

    else:
        word_list = get_glove_words(args.glove_path)
        vocab.add(word_list)

    return vocab


def collate_fn(batch, args):
    # print(batch[3].shape())
    lens = [len(row[0]) for row in batch]
    bsz, max_seq_len = len(batch), max(lens)
    lens_spec = [row[3].size()[1] for row in batch]
    spec_dim = batch[0][3].shape[0]
    max_spec_len = max(lens_spec)

    mask_tensor = torch.zeros(bsz, max_seq_len).long()
    text_tensor = torch.zeros(bsz, max_seq_len).long()
    segment_tensor = torch.zeros(bsz, max_seq_len).long()


    spec_tensor = torch.zeros([bsz, spec_dim, max_spec_len])
    
    for i_batch, (input_row, length) in enumerate(zip(batch, lens_spec)):
        spec_ = input_row[3]
        spec_tensor[i_batch, :, :length] = spec_

    # spec_tensor = torch.stack([row[3] for row in batch])
    img_tensor = torch.stack([row[2] for row in batch])
    tgt_tensor = torch.cat([row[4] for row in batch])

    for i_batch, (input_row, length) in enumerate(zip(batch, lens)):
        tokens, segment = input_row[:2]
        text_tensor[i_batch, :length] = tokens
        segment_tensor[i_batch, :length] = segment
        mask_tensor[i_batch, :length] = 1

    idx = torch.cat([row[5] for row in batch]).long()
    
    return text_tensor, segment_tensor, mask_tensor, img_tensor, spec_tensor, tgt_tensor, idx


def get_data_loaders(args):
    tokenizer = (
        BertTokenizer.from_pretrained(args.bert_model, do_lower_case=True).tokenize if args.model in ["IB_AVT","IB_AVT_B","IB_AVT_MLU","IB_AVT_MMpareto"] else str.split
    )

    transforms = get_transforms()

    # args.labels, args.label_freqs = get_labels_and_frequencies(
    #     os.path.join(args.data_path, args.task, "train.jsonl")
    # )
    vocab = get_vocab(args)
    args.vocab = vocab
    args.vocab_sz = vocab.vocab_sz
    # args.n_classes = len(args.labels)

    train = IEMODataset(
        args,
        tokenizer,
        vocab,
        transforms,
        mode='train'
        )

    args.train_data_len = len(train)

    dev = IEMODataset(
        args,
        tokenizer,
        vocab,
        transforms,
        mode='dev'
    )

    collate = functools.partial(collate_fn, args=args)

    train_loader = DataLoader(
        train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.n_workers,
        collate_fn=collate,
    )

    val_loader = DataLoader(
        dev,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.n_workers,
        collate_fn=collate,
    )

    if args.noise>0.0:
        if args.noise_type=='Gaussian':
            print('Gaussian')
            test_transforms=get_GaussianNoisetransforms(args.noise)
        elif args.noise_type=='Salt':
            print("Salt")
            test_transforms = get_SaltNoisetransforms(args.noise)
    else:
        test_transforms=transforms


    test_set = IEMODataset(
        args,
        tokenizer,
        vocab,
        test_transforms,
        mode='test'
    )

    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.n_workers,
        collate_fn=collate,
    )

   

    return train_loader, val_loader, test_loader


















import argparse

def get_arguments():
    parser = argparse.ArgumentParser()

    # dataset 相关参数

    parser.add_argument("--data_path", type=str, default='/data/users/wmx/Trian_datasets/Affections/IEMOCAP')
    parser.add_argument("--bert_model", type=str, default="./bert-base-uncased")#
    parser.add_argument('--batch_size', default=6, type=int)
    parser.add_argument('--mask_percent', default=0.6, type=float, help='mask percent in training')
    parser.add_argument('--LOAD_SIZE', default=256, type=int)
    parser.add_argument('--FiNE_SIZE', default=224, type=int)
    parser.add_argument('--model', default='IB_AVT', type=str, choices=['IB', 'IB_VT', 'concatbert', 'mmbt', 'latefusion', 'tmc'])
    parser.add_argument("--glove_path", type=str, default="./datasets/glove_embeds/glove.840B.300d.txt")
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--n_classes", type=int, default=4)
    # 训练相关参数
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--noise_type", type=str, default="Gaussian")
    parser.add_argument("--n_workers", type=int, default=4)
    parser.add_argument("--fps", type=int, default=4)

    return parser.parse_args()



if __name__ == "__main__":

    args = get_arguments()
    trian_loader, val_loader, test_loader = get_data_loaders(args)
    for i, (text, segment, mask, img, spec, tgt, idx) in enumerate(trian_loader):
        # print(text.size(), segment.size(), mask.size(), img.size(), spec.size(), tgt.size(), idx.size())
        print("dangqian")
        # print(spec.size())
        # break   

    