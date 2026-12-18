import math
import random
import numpy as np
import sys
from tqdm import tqdm
import pickle
import json


class BookGraph(object):

    def __init__(self):
        self.G = dict()

        with open('./data/book/fea_item/item_feature.pkl', 'rb') as f:
            self.raw_item_feature = pickle.load(f)
        with open('./data/book/fea_item/small_to_large.pkl', 'rb') as f:
            self.raw_small_to_large = pickle.load(f)

        self.user_map = {}
        self.item_map = {}
        self.feature_map = {}
        self._build()

    def _build(self):

        with open('./data/book/UI_Interaction_data/review_dict_train.json', 'r', encoding='utf-8') as f:
            ui_train = json.load(f)
        print('Loaded interactions from UI_Interaction_data/review_dict_train.json')


        try:
            with open('./data/book/Graph_generate_data/user_dict.json', 'r', encoding='utf-8') as f:
                user_dict = json.load(f)
        except FileNotFoundError:
            user_dict = {}


        orig_users = list(ui_train.keys())

        orig_items = set()
        for u, items in ui_train.items():
            for it in items:
                try:
                    orig_items.add(int(it))
                except Exception:
                    continue
        for u, ud in user_dict.items():
            for it in ud.get('like', []):
                try:
                    orig_items.add(int(it))
                except Exception:
                    continue
        for it in self.raw_item_feature.keys():
            orig_items.add(int(it))
        orig_items = list(orig_items)


        orig_features = list(self.raw_small_to_large.keys())


        self.user_map = {int(u): idx for idx, u in enumerate(sorted(orig_users, key=int))}
        self.item_map = {int(it): idx for idx, it in enumerate(sorted(orig_items))}
        self.feature_map = {k: idx for idx, k in enumerate(sorted(orig_features))}


        self.G['user'] = {}
        for orig_u, uid in self.user_map.items():
            interacts = []
            if str(orig_u) in ui_train:
                for i in ui_train[str(orig_u)]:
                    try:
                        iid = int(i)
                    except Exception:
                        continue
                    if iid in self.item_map:
                        interacts.append(self.item_map[iid])

            friends_list = []
            like_list = []
            if str(orig_u) in user_dict:
                for fu in user_dict[str(orig_u)].get('friends', []):
                    try:
                        fu_id = int(fu)
                    except Exception:
                        continue
                    if fu_id in self.user_map:
                        friends_list.append(self.user_map[fu_id])
                for li in user_dict[str(orig_u)].get('like', []):
                    try:
                        li_id = int(li)
                    except Exception:
                        continue
                    if li_id in self.item_map:
                        like_list.append(self.item_map[li_id])

            self.G['user'][uid] = {
                'interact': tuple(interacts),
                'friends': tuple(friends_list),
                'like': tuple(like_list)
            }


        self.G['item'] = {}
        for orig_item, iid in self.item_map.items():
            fea = []
            raw_feats = self.raw_item_feature.get(str(orig_item), self.raw_item_feature.get(orig_item, []))
            for feature in raw_feats:
                if feature in self.feature_map:
                    fea.append(self.feature_map[feature])
                else:
                    continue
            self.G['item'][iid] = {
                'belong_to': tuple(sorted(set(fea))),
                'interact': tuple(()),
                'belong_to_large': tuple(())
            }


        for uid in self.G['user']:
            for iid in self.G['user'][uid]['interact']:
                self.G['item'][iid]['interact'] += tuple([uid])


        self.G['feature'] = {}
        for orig_feat, fid in self.feature_map.items():
            linked = self.raw_small_to_large.get(orig_feat, [])
            self.G['feature'][fid] = {
                'link_to_feature': tuple(linked),
                'like': tuple(()),
                'belong_to': tuple(())
            }


        for iid in self.G['item']:
            for feat in self.G['item'][iid]['belong_to']:
                self.G['feature'][feat]['belong_to'] += tuple([iid])
