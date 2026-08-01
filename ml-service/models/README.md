# Model Dosyaları

Bu klasöre Google Drive'daki `.pth` model ağırlıklarını koyun.

## Beklenen Dosya İsimleri

Aşağıdaki formatı takip eden dosyalar otomatik olarak tanınır:

```
best_clam_{encoder_tag}_{norm_method}_fold{1-5}.pth
```

### Örnek Dosyalar

```
# ResNet50 + None
best_clam_resnet50_none_fold1.pth
best_clam_resnet50_none_fold2.pth
best_clam_resnet50_none_fold3.pth
best_clam_resnet50_none_fold4.pth
best_clam_resnet50_none_fold5.pth

# EfficientNet-B3 + None
best_clam_efficientnet_b3_none_fold1.pth
best_clam_efficientnet_b3_none_fold2.pth
...

# ViT-Base + None
best_clam_vit_base_patch16_224_none_fold1.pth
...

# DINOv2 + None
best_clam_vit_base_patch14_dinov2_none_fold1.pth
...

# DINOv2 + Macenko
best_clam_vit_base_patch14_dinov2_macenko_fold1.pth
...
```

## Google Drive'dan İndirme

1. Google Drive'da `KidneyCancerProject/models/` klasörüne gidin
2. Tüm `.pth` dosyalarını seçip indirin
3. Bu `models/` klasörüne kopyalayın
