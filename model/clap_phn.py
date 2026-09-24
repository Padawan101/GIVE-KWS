

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


'''
Loss 参数: (audio_features  text_features) prob, (audio_phn, text_phn) mask
'''


class ContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature
        
    def forward(self, audio_features, text_features):
        batch_size = audio_features.shape[0]
        audio_features = audio_features / audio_features.norm(dim=1, keepdim=True)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)
        logits = torch.matmul(audio_features, text_features.T) / self.temperature
        labels = torch.arange(batch_size).to(audio_features.device)
        loss_i2t = nn.CrossEntropyLoss()(logits, labels)
        loss_t2i = nn.CrossEntropyLoss()(logits.T, labels)
        return (loss_i2t + loss_t2i) / 2

class ContrastiveLoss_mask(nn.Module):
    def __init__(self, temperature=0.1):
        super(ContrastiveLoss_mask, self).__init__()
        self.temperature = temperature
        
    def forward(self, audio_features, text_features, a_g2p, a_g2pmask=None):
        '''
        4, 128
        a_g2p mask phn
        audio_features, text_features,  phone_prob embedding
        a_g2p, a_g2pmask,  mask embedding
        '''
        batch_size = audio_features.shape[0]
        audio_features = audio_features / audio_features.norm(dim=1, keepdim=True)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)
        logits = torch.matmul(audio_features, text_features.T) / self.temperature

        labels = torch.arange(batch_size).to(audio_features.device)
        if a_g2pmask is not None:
            paired_label = torch.masked_select(a_g2p, a_g2pmask.bool().squeeze(-1)).unsqueeze(1)
        similarity_matrix = (a_g2p.unsqueeze(1) == a_g2p.unsqueeze(0))
        similarity_matrix.fill_diagonal_(False)
        logits[similarity_matrix] = -float('inf')

        loss_i2t = nn.CrossEntropyLoss()(logits, labels)
        loss_t2i = nn.CrossEntropyLoss()(logits.T, labels)
        return (loss_i2t + loss_t2i) / 2



class ContrastiveLoss_mask_utt(nn.Module):
    def __init__(self, temperature=0.1):
        super(ContrastiveLoss_mask_utt, self).__init__()
        self.temperature = temperature
        
    def forward(self, audio_features, text_features, a_g2p, a_g2pmask=None):
        '''
        4, 128
        a_g2p mask phn
        audio_features, text_features,  phone_prob embedding
        a_g2p, a_g2pmask,  mask embedding
        '''
        batch_size = audio_features.shape[0]
        audio_features = audio_features / audio_features.norm(dim=1, keepdim=True)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)
        logits = torch.matmul(audio_features, text_features.T) / self.temperature

        labels = torch.arange(batch_size).to(audio_features.device)
        if a_g2pmask is not None:
            paired_label = torch.masked_select(a_g2p, a_g2pmask.bool().squeeze(-1)).unsqueeze(1)
        # similarity_matrix = (a_g2p.unsqueeze(1) == a_g2p.unsqueeze(0))
        similarity_matrix = (a_g2p.unsqueeze(1) == a_g2p.unsqueeze(0)).all(dim=-1)
        
        similarity_matrix.fill_diagonal_(False)
        logits[similarity_matrix] = -float('inf')


        loss_i2t = nn.CrossEntropyLoss()(logits, labels)
        loss_t2i = nn.CrossEntropyLoss()(logits.T, labels)
        return (loss_i2t + loss_t2i) / 2


class ContrastiveLossword_mask(nn.Module):
    def __init__(self, temperature=0.1):
        super(ContrastiveLossword_mask, self).__init__()
        self.temperature = temperature
        
    def forward(self, audio_features, text_features, a_g2p, a_g2pmask=None):
        '''
        4, 128
        a_g2p mask phn
        audio_features, text_features,  phone_prob embedding
        a_g2p, a_g2pmask,  mask embedding
        '''
        batch_size = audio_features.shape[0]
        audio_features = audio_features / audio_features.norm(dim=1, keepdim=True)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)
        logits = torch.matmul(audio_features, text_features.T) / self.temperature

        labels = torch.arange(batch_size).to(audio_features.device)
        if a_g2pmask is not None:
            paired_label = torch.masked_select(a_g2p, a_g2pmask.bool().squeeze(-1)).unsqueeze(1)
        similarity_matrix = torch.tensor([[s1 == s2 for s2 in a_g2p] for s1 in a_g2p])
        similarity_matrix.fill_diagonal_(False)
        logits[similarity_matrix] = -float('inf')


        loss_i2t = nn.CrossEntropyLoss()(logits, labels)
        loss_t2i = nn.CrossEntropyLoss()(logits.T, labels)
        return (loss_i2t + loss_t2i) / 2

class IntraWordInfoNCE(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, phone_embeds, phone_ids, word_group_ids):
        """
        phone_embeds:   [N_total_phones, D]  整個 batch flatten 的 phone embedding
        phone_ids:      [N_total_phones]     每個 phone 的 category id
        word_group_ids: [N_total_phones]     每個 phone 屬於哪個 word (同 word 同 id)
        """
        device = phone_embeds.device
        N = phone_embeds.shape[0]
        if N < 2:
            return torch.tensor(0.0, device=device, requires_grad=True)

        embeds = F.normalize(phone_embeds, dim=1)
        logits = torch.matmul(embeds, embeds.T) / self.temperature  # [N, N]

        # 只在「同一個 word」內部做 contrastive:跨 word 的位置 mask 成 -inf
        same_word = (word_group_ids.unsqueeze(1) == word_group_ids.unsqueeze(0))  # [N, N]

        # positive: 同 word 且同 phone category(含自己以外的重複 phone)
        same_phone = (phone_ids.unsqueeze(1) == phone_ids.unsqueeze(0))
        positive_mask = same_word & same_phone
        positive_mask.fill_diagonal_(False)  # 自己不算正樣本(但下面會把自己排除)

        # 對每個 anchor,候選集 = 同 word 的所有其他 phone(含正負)
        # 跨 word 的全部 mask 掉
        candidate_mask = same_word.clone()
        candidate_mask.fill_diagonal_(False)

        loss = 0.0
        n_valid = 0
        for i in range(N):
            cand = candidate_mask[i]               # 同 word 的其他 phone
            if cand.sum() == 0:
                continue                            # word 內只有它自己,跳過
            pos = positive_mask[i] & cand           # 同 word 同 phone
            row_logits = logits[i][cand]            # 候選的 logits
            row_labels = pos[cand].float()          # 哪些是正樣本

            if row_labels.sum() == 0:
                # word 內沒有同 phone 的正樣本 → 用「自己 vs 候選」的 InfoNCE
                # 此時把「自己」當唯一正樣本(self-similarity),候選全當負
                # 退化情況:鼓勵 anchor 跟同 word 其他 phone 拉開
                # 做法:logits 加上 self,label 指向 self
                self_logit = (embeds[i] @ embeds[i]) / self.temperature
                full_logits = torch.cat([self_logit.unsqueeze(0), row_logits])
                label = torch.tensor(0, device=device)  # self 在 index 0
                loss = loss + F.cross_entropy(full_logits.unsqueeze(0), label.unsqueeze(0))
            else:
                # 有同 phone 正樣本 → 標準 multi-positive InfoNCE
                # 用 log-sum-exp 形式
                exp_logits = torch.exp(row_logits)
                pos_sum = (exp_logits * row_labels).sum()
                all_sum = exp_logits.sum()
                loss = loss + (-torch.log(pos_sum / (all_sum + 1e-8) + 1e-8))
            n_valid += 1

        if n_valid == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
        return loss / n_valid

class IntraWordSeparation(nn.Module):
    def __init__(self, margin=0.3):
        super().__init__()
        self.margin = margin

    def forward(self, phone_embeds, phone_ids, word_group_ids):
        """同 word 內，不同 phone category 的 pair，cos sim 超過 margin 就罰。"""
        device = phone_embeds.device
        N = phone_embeds.shape[0]
        if N < 2:
            return torch.tensor(0.0, device=device, requires_grad=True)

        embeds = F.normalize(phone_embeds, dim=1)
        cos = torch.matmul(embeds, embeds.T)  # [N, N]

        same_word = (word_group_ids.unsqueeze(1) == word_group_ids.unsqueeze(0))
        diff_phone = (phone_ids.unsqueeze(1) != phone_ids.unsqueeze(0))
        mask = same_word & diff_phone  # 同 word 不同 phone 的位置
        mask = torch.triu(mask, diagonal=1)  # 上三角避免重複計算

        if mask.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        violating = F.relu(cos[mask] - self.margin)  # 超過 margin 的部分
        return violating.mean()
