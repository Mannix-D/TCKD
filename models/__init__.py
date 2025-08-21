#!/usr/bin/env python3
#
# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.



from .TCKD_AVT import TCKD_AVT



MODELS = {

    "TCKD_AVT": TCKD_AVT,

}


def get_model(args):
    # print(args.model)
    return MODELS[args.model](args)