@echo off
REM ===================================================================
REM  Final experiments for the journal paper (run overnight, ~6-8 hours)
REM  1) SAGE defence with keep-own (3 seeds) + MixAll
REM  2) Scene spoofing, all 19 attack types, 3 seeds per model
REM  3) Number of colluding vehicles k = 1, 2, 4 (five strongest spoof types)
REM  Uses the step16_scene_spoof.py from this package (new --k option).
REM ===================================================================
call F:\vanet_env\Scripts\activate
cd /d F:\hiwa\vanet_project
set B=F:\hiwa\GAN
set V2=%B%\results_mixed_v2
set SG=%B%\results_sage
if not exist %V2%\mixall_sage mkdir %V2%\mixall_sage
set FAILED=

echo [1/4] SAGE + keep-own, 3 seeds
python step9_train_mixed.py --cache %B%\dl_cache --out %V2% --eval-split test --seeds 0,1,2 --lr 0.001 --encoder lstm --nb-agg sage --name lsage_own --mix-q 0.5 --keep-own --zero-features n_msgs_1s,n_pseudos_1s || set FAILED=%FAILED% 1
echo [2/4] MixAll for lsage_own
python step8c_mixall_variants.py --features %B%\mixall\features --main-features %B%\veremi_features_v3 --cache %B%\dl_cache --final %B%\results_final --extra %B%\results_extra --mixed %B%\results_mixed --out %V2%\mixall_sage --variants "lsage_own:%V2%:0,1,2;lsage_mixnd:%SG%:0,1,2;lsage:%SG%:0,1,2" || set FAILED=%FAILED% 2

set M=
for %%s in (0 1 2) do call set M=%%M%%tmodel_s%%s:%B%\results_final\tmodel_multi_vehicle_seed%%s;tmixnd_own_s%%s:%V2%\tmixnd_own_multi_vehicle_seed%%s;lsage_s%%s:%SG%\lsage_multi_vehicle_seed%%s;lsage_own_s%%s:%V2%\lsage_own_multi_vehicle_seed%%s;
set M=%M:~0,-1%

echo [3/4] scene spoofing, 3 seeds per model
python step16_scene_spoof.py --cache %B%\dl_cache --out %B%\results_spoof_final --models "%M%" || set FAILED=%FAILED% 3

echo [4/4] number of colluding vehicles
set MK=tmodel:%B%\results_final\tmodel_multi_vehicle_seed0;tmixnd_own:%V2%\tmixnd_own_multi_vehicle_seed0;lsage:%SG%\lsage_multi_vehicle_seed0;lsage_own:%V2%\lsage_own_multi_vehicle_seed0
for %%k in (1 2 4) do (
  python step16_scene_spoof.py --cache %B%\dl_cache --out %B%\results_spoof_k%%k --k %%k --spoof-types 14,3,15,1,7 --n-boot 300 --models "%MK%" || set FAILED=%FAILED% 4-k%%k
)

echo.
if defined FAILED (echo FAILED steps:%FAILED% - send me a screenshot) else (echo All steps finished.)
echo Send me: %V2%\mixall_sage\mixall_variants.txt, %B%\results_spoof_final\scene_spoof_report.txt,
echo          and scene_spoof_report.txt from results_spoof_k1, results_spoof_k2, results_spoof_k4
pause
