# AHN3-to-AHN4 temporal transfer

The AHN3-defined cohort contains 34,467 paired 50 m units across 15 forests. AHN4 outcomes were not used for maturity selection.
Held-out predictions cover 34,312 units across 74 site-folds. One fold was omitted because fewer than 150 buffered training units remained.

## Median performance across sites

```text
          outcome             comparison  sites  median_rmse  mean_rmse  median_r2  median_bias  median_spearman
          entropy      contemporary_ahn4     15       0.1805     0.1989     0.4643      -0.0070           0.6720
          entropy         no_change_ahn4     15       0.1935     0.2233     0.2086      -0.0569           0.8162
          entropy       predicted_change     15       0.2414     0.2708    -1.1548      -0.1113           0.0649
          entropy         same_time_ahn3     15       0.1624     0.1702     0.5099      -0.0060           0.7063
          entropy temporal_transfer_ahn4     15       0.2576     0.2981    -0.3964      -0.1190           0.5743
          entropy            zero_change     15       0.1935     0.2233    -0.4521      -0.0569              NaN
        height_cv      contemporary_ahn4     15       0.0844     0.0867     0.3010      -0.0003           0.5433
        height_cv         no_change_ahn4     15       0.0927     0.0897     0.2740       0.0018           0.7310
        height_cv       predicted_change     15       0.1062     0.1091    -1.0434       0.0245           0.0828
        height_cv         same_time_ahn3     15       0.0800     0.0790     0.3656      -0.0019           0.6079
        height_cv temporal_transfer_ahn4     15       0.1082     0.1167    -0.1254       0.0269           0.4553
        height_cv            zero_change     15       0.0927     0.0897    -0.7746       0.0018              NaN
      height_sd_m      contemporary_ahn4     15       0.9278     0.9564     0.2813      -0.0611           0.5591
      height_sd_m         no_change_ahn4     15       0.6374     0.6378     0.6647       0.0368           0.8748
      height_sd_m       predicted_change     15       0.9666     1.1605    -3.4894       0.5491           0.0004
      height_sd_m         same_time_ahn3     15       0.9209     0.9689     0.3590      -0.0497           0.6163
      height_sd_m temporal_transfer_ahn4     15       1.4467     1.3693    -0.3005       0.4446           0.5185
      height_sd_m            zero_change     15       0.6374     0.6378    -0.3971       0.0368              NaN
     p95_height_m      contemporary_ahn4     15       2.1956     2.4478     0.3748      -0.1524           0.6190
     p95_height_m         no_change_ahn4     15       1.0673     1.1033     0.8765      -0.5143           0.9747
     p95_height_m       predicted_change     15       2.1793     2.4227    -9.4213       1.0003           0.0934
     p95_height_m         same_time_ahn3     15       2.1126     2.4016     0.4096      -0.0559           0.6320
     p95_height_m temporal_transfer_ahn4     15       3.1341     3.2437    -0.1181       0.5837           0.5334
     p95_height_m            zero_change     15       1.0673     1.1033    -0.9009      -0.5143              NaN
pulse_penetration      contemporary_ahn4     15       0.0441     0.0454     0.5448      -0.0007           0.6816
pulse_penetration         no_change_ahn4     15       0.1149     0.1168    -1.3962      -0.0993           0.6344
pulse_penetration       predicted_change     15       0.1012     0.1029    -2.0963      -0.0933           0.3277
pulse_penetration         same_time_ahn3     15       0.0367     0.0385     0.5140      -0.0015           0.6880
pulse_penetration temporal_transfer_ahn4     15       0.1038     0.1049    -1.2422      -0.0931           0.6360
pulse_penetration            zero_change     15       0.1149     0.1168    -3.1334      -0.0993              NaN
          sigma_z      contemporary_ahn4     15       0.8830     0.9039     0.2727      -0.0753           0.5459
          sigma_z         no_change_ahn4     15       0.5773     0.6339     0.6485      -0.0032           0.8702
          sigma_z       predicted_change     15       0.9496     1.0733    -3.6588       0.4141           0.0629
          sigma_z         same_time_ahn3     15       0.8907     0.9188     0.3052      -0.0474           0.6010
          sigma_z temporal_transfer_ahn4     15       1.2699     1.2786    -0.2610       0.3599           0.4908
          sigma_z            zero_change     15       0.5773     0.6339    -0.4635      -0.0032              NaN
```

## Paired spatial-block bootstrap

Positive delta-RMSE values mean that temporal transfer was worse than the comparator.

```text
          outcome                    contrast  median_delta_rmse  lower_95  upper_95  replicates
          entropy    temporal_minus_same_time             0.1053    0.0907    0.1251        2000
          entropy temporal_minus_contemporary             0.0793    0.0647    0.1016        2000
          entropy    temporal_minus_no_change             0.0820    0.0625    0.0987        2000
          entropy predicted_change_minus_zero             0.0557    0.0228    0.0757        2000
        height_cv    temporal_minus_same_time             0.0251    0.0201    0.0317        2000
        height_cv temporal_minus_contemporary             0.0174    0.0130    0.0221        2000
        height_cv    temporal_minus_no_change             0.0310    0.0234    0.0366        2000
        height_cv predicted_change_minus_zero             0.0191    0.0144    0.0232        2000
      height_sd_m    temporal_minus_same_time             0.3044    0.2380    0.3846        2000
      height_sd_m temporal_minus_contemporary             0.3137    0.2535    0.3886        2000
      height_sd_m    temporal_minus_no_change             0.7261    0.6648    0.7838        2000
      height_sd_m predicted_change_minus_zero             0.4902    0.4241    0.5643        2000
     p95_height_m    temporal_minus_same_time             0.6456    0.5304    0.8294        2000
     p95_height_m temporal_minus_contemporary             0.6178    0.5014    0.8143        2000
     p95_height_m    temporal_minus_no_change             2.1683    1.9869    2.3340        2000
     p95_height_m predicted_change_minus_zero             1.3308    1.1731    1.5133        2000
pulse_penetration    temporal_minus_same_time             0.0663    0.0617    0.0707        2000
pulse_penetration temporal_minus_contemporary             0.0605    0.0564    0.0629        2000
pulse_penetration    temporal_minus_no_change            -0.0131   -0.0170   -0.0096        2000
pulse_penetration predicted_change_minus_zero            -0.0132   -0.0188   -0.0107        2000
          sigma_z    temporal_minus_same_time             0.2944    0.2310    0.3745        2000
          sigma_z temporal_minus_contemporary             0.2919    0.2262    0.3666        2000
          sigma_z    temporal_minus_no_change             0.6406    0.5950    0.7078        2000
          sigma_z predicted_change_minus_zero             0.4390    0.3579    0.5077        2000
```

## Interpretation boundary

The temporal penalty includes ecological change and differences between AHN3 and AHN4 acquisition conditions. It is not a pure estimate of biological change.
