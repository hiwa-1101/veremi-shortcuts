@echo off
REM  Scene spoofing v2: the target's own physical vehicle (e.g. its Sybil pseudonyms) is never
REM  treated as a colluder. Copy step16_scene_spoof.py (new version) into F:\hiwa\vanet_project.
call F:\vanet_env\Scripts\activate
cd /d F:\hiwa\vanet_project
set B=F:\hiwa\GAN
set OUT=%B%\results_spoof_v2
if not exist %OUT% mkdir %OUT%
set MODELS=tmodel:%B%\results_final\tmodel_multi_vehicle_seed0;tmix:%B%\results_mixed\tmix_multi_vehicle_seed0;tmix_nodens:%B%\results_mixed\tmix_nodens_multi_vehicle_seed0;lsage:%B%\results_sage\lsage_multi_vehicle_seed0;lsage_mixnd:%B%\results_sage\lsage_mixnd_multi_vehicle_seed0
python step16_scene_spoof.py --cache %B%\dl_cache --out %OUT% --models "%MODELS%" && echo Finished. || echo FAILED - send me a screenshot
echo Send me: %OUT%\scene_spoof_report.txt
pause
