import torch
from model.tva_model import TVA_KWS_PLCL_AVmask
import argparse

def create_mock_data():
    B = 2
    data = {
        'anc_audi_mask': torch.ones(B, 100, 1),
        'com_audi_mask': torch.ones(B, 100, 1),
        'anc_vide_mask': torch.ones(B, 50, 1),
        'com_vide_mask': torch.ones(B, 50, 1),
        'anc_text_mask': torch.ones(B, 10, 1),
        'com_text_mask': torch.ones(B, 10, 1),
        
        'anc_audi_fea': torch.randn(B, 100, 384),
        'com_audi_fea': torch.randn(B, 100, 384),
        'anc_vide_fea': torch.randn(B, 50, 256),
        'com_vide_fea': torch.randn(B, 50, 256),
        'anc_text_fea': torch.randn(B, 10, 256),
        'com_text_fea': torch.randn(B, 10, 256),
        
        'anc_phn_list': torch.zeros(B, 10),
        'com_phn_list': torch.zeros(B, 10),
        
        'clean_com_audi_fea': torch.randn(B, 100, 384)
    }
    
    meta = {
        'label': torch.tensor([1, 0]),
        'snr_used': torch.tensor([5, -10])
    }
    
    fa_path = {
        'anc_fa_path': ["mock"] * B,
        'com_fa_path': ["mock"] * B
    }
    return data, meta, fa_path

def test_dli():
    args = argparse.Namespace()
    args.vgm_mode = 'original'
    args.loss_balance = 'none'
    args.lambda_inv = 1.0
    args.inv_teacher_mask = 'on'
    args.inv_temperature = 1.0
    args.gca_position = 'pre'
    args.mam_substitution = 'on'
    args.video_encoder = 'cnn_resnet'
    
    # Monkey-patch all alignment pooling functions to avoid parsing mock TextGrid strings
    import model.tva_model
    model.tva_model.exat_pooled_fea = lambda *args, **kwargs: 1
    model.tva_model.tv_exatphone_pool = lambda *args, **kwargs: 1
    model.tva_model.ta_exatphone_pool = lambda *args, **kwargs: 1
    model.tva_model.vv_exatphone_pool = lambda *args, **kwargs: 1
    model.tva_model.va_exatphone_pool = lambda *args, **kwargs: 1
    model.tva_model.av_exatphone_pool = lambda *args, **kwargs: 1
    model.tva_model.aa_exatphone_pool = lambda *args, **kwargs: 1
    model.tva_model.stack_frame_labels = lambda path, length, dev: torch.zeros((len(path), length), dtype=torch.long, device=dev)

    model = TVA_KWS_PLCL_AVmask(args=args)
    model.cuda()
    model.train()
    
    # Move a dict of tensors to cuda
    def to_cuda(d):
        for k, v in d.items():
            if isinstance(v, torch.Tensor):
                d[k] = v.cuda()
        return d
    
    # 2. Identical input test (L_inv ~ 0)
    print("Test 2: Identical inputs L_inv ~ 0")
    data, meta, fa_path = create_mock_data()
    data = to_cuda(data)
    meta = to_cuda(meta)
    
    # Force clean == noisy (also need MAM off in student so dropout is the only diff)
    model.mam_substitution = 'off'
    data['clean_com_audi_fea'] = data['com_audi_fea'].clone()
    
    out = model(data, meta, fa_path, modality='tva_va')
    inv_loss = out[21]
    print(f"  inv_loss (should be near 0): {inv_loss.item()}")
    
    # 5. Mode restoration & Exceptions
    print("\nTest 5: Mode restoration & Exceptions")
    print(f"  Before: model.training = {model.training}")
    original_forward = model.fc_tva_va.forward
    def mock_forward(*args, **kwargs):
        if not model.training:  # inside teacher pass
            raise ValueError("Intentional Exception")
        return original_forward(*args, **kwargs)
    
    model.fc_tva_va.forward = mock_forward
    try:
        model(data, meta, fa_path, modality='tva_va')
    except ValueError as e:
        print(f"  Caught expected exception: {e}")
    print(f"  After exception: model.training = {model.training} (Should be True)")
    
    model.fc_tva_va.forward = original_forward
    
    # 6. Teacher mask logic
    print("\nTest 6: Teacher mask logic")
    data, meta, fa_path = create_mock_data()
    data = to_cuda(data)
    meta = to_cuda(meta)
    original_fc = model.fc_tva_va.forward
    
    def spoof_teacher_correct(embd):
        if not model.training:
            return torch.tensor([[10.0], [-10.0]], device=embd.device)
        return original_fc(embd)
        
    model.fc_tva_va.forward = spoof_teacher_correct
    out = model(data, meta, fa_path, modality='tva_va')
    print(f"  Both correct mask ratio: {out[22].item()} (Should be 1.0)")
    
    def spoof_teacher_wrong(embd):
        if not model.training:
            return torch.tensor([[-10.0], [10.0]], device=embd.device)
        return original_fc(embd)
    
    model.fc_tva_va.forward = spoof_teacher_wrong
    out = model(data, meta, fa_path, modality='tva_va')
    print(f"  Both wrong mask ratio: {out[22].item()} (Should be 0.0)")
    print(f"  inv_loss with both wrong mask: {out[21].item()} (Should be 0.0)")

if __name__ == '__main__':
    test_dli()
