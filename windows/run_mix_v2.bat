@echo off
REM ===================================================================
REM  Mixed-scene training v2 (--keep-own): the target's own physical vehicle
REM  (e.g. its Sybil pseudonyms) is never swapped during training.
REM  Step 1 decides on VALIDATION; steps 2-4 give the test, MixAll and spoof results.
REM  Copy step9_train_mixed.py (new) into F:\hiwa\vanet_project. About 2-3 hours.
REM ===================================================================
call F:\vanet_env\Scripts\activate
cd /d F:\hiwa\vanet_project
set B=F:\hiwa\GAN
set OUT=%B%\results_mixed_v2
if not exist %OUT% mkdir %OUT%
set C=--cache %B%\dl_cache --out %OUT% --lr 0.001 --mix-q 0.5 --zero-features n_msgs_1s,n_pseudos_1s
set FAILED=

echo [1/4] validation: old mixed-scene vs keep-own (seed 0)
python step9_train_mixed.py %C% --eval-split val --seeds 0 --name tmixnd_old || set FAILED=%FAILED% 1a
python step9_train_mixed.py %C% --eval-split val --seeds 0 --name tmixnd_own --keep-own || set FAILED=%FAILED% 1b
echo [2/4] test: keep-own, 3 seeds
python step9_train_mixed.py %C% --eval-split test --seeds 0,1,2 --name tmixnd_own --keep-own || set FAILED=%FAILED% 2
echo [3/4] MixAll
python step8c_mixall_variants.py --features %B%\mixall\features --main-features %B%\veremi_features_v3 --cache %B%\dl_cache --final %B%\results_final --extra %B%\results_extra --mixed %B%\results_mixed --out %OUT% --variants "tmixnd_own:%OUT%:0,1,2;tmix_nodens:mixed:0,1,2" || set FAILED=%FAILED% 3
echo [4/4] scene spoofing
python step16_scene_spoof.py --cache %B%\dl_cache --out %OUT% --models "tmix_nodens:%B%\results_mixed\tmix_nodens_multi_vehicle_seed0;tmixnd_own:%OUT%\tmixnd_own_multi_vehicle_seed0" || set FAILED=%FAILED% 4

echo.
if defined FAILED (echo FAILED steps:%FAILED% - send me a screenshot) else (echo All steps finished.)
echo Send me: %OUT%\mixall_variants.txt, %OUT%\scene_spoof_report.txt and the two *_val_seed0.json files
pause
