1. you run this mac vesrion of code with pyhton environment that you created (ne conda) in sicer to activate it you run:
source ~/Desktop/mag\ 2.letnik/Magisterska/pinto_public_repo/pinto_env/bin/activate
you start training with (ni treba python3.10 ker mas ti ze python virtual env): 
python train_diffusion.py  


2. to generate a dataset, run dataset.py ONCE

3. verzije:
 - ti mas pr seb na kompu verzijo called PINTO_PUBLIC_REPO (old + new code kao za github optimized)
 - na windows kompu mas NEW_PINTO_GITHUB_CLEAN code k je sam ta novi pomembni filei iz maca
 - testing ce je ista koda, mas pa na macu v downloadsih NEW_PINTO_GITHUB_CLEAN k je ubisvtu copy paste windows kode za testiranje ce sta enaki. Vse isto razen  tf.** goes v  ops.** v fourier embeddingu
 - version k jo lhko postas na github je v downloadsih pod mapco called NEW_PINTO_GITHUB_CLEAN_tega_lahko_postas_na_github
 - version k je na macu k se uci se parameters weights ampk je ubistvu isti optimized NEW_PINTO je v mapci called PINTO_PUBLIC_REPO:
 /Users/petrakuralt/Desktop/mag 2.letnik/Magisterska/pinto_public_repo/pinto_solver/trainer.py
PINTO 3D DIFFUSION JE ZDJ NA GITHUBU CALLED pinto_2d BC I WAS HIGH IN UBISTVU BI MOGU BIT 3D BUT YEA

4. keras je api za tensorflow. 
tf version on mac: 2.20.0
keras version on mac: 3.12.0

tf version on windows event-horizont: 2.10.0
keras version on windows event-horizont: 2.10.0

you can call tf.linalg.matmul(x, B) on older keras versions, but not on new ones, you have to do ops.matmul(x, B)

tf version on windows event-horizont: 2.10.0
keras version on windows event-horizont: 2.10.0
tf version on windows event-horizont: 2.10.0
keras version on windows event-horizont: 2.10.0



5. da pozenes v sshju da ti ne crkne terminal. logga ti v train.log:
Start-Process powershell -ArgumentList '-NoProfile -Command "cd C:\Users\petra\Desktop\3d_diffusion_github\pinto_2d; python train_diffusion_3d.py *> train.log"' -WindowStyle Hidden


ker zdj runnajo v backgroundu jih mors izklopt!!!!! careful with this!:
- first check keri runnajo:
Get-CimInstance Win32_Process | Where-Object {$_.CommandLine -match "train_diffusion_3d.py"} | Select-Object ProcessId, Name, CommandLine

- nato kill them:
 Stop-Process -Id 123

-------------------------------------- 3d diffusion --------------------------------------------
- model_3d, diffusion_3d, train_diffusion_3d, train_steps_3d. run by train_diffusion_3d
- dataset loader rabi se load_dataset() funkcijo v 3d!!!!
- WE FIRST TRAIN WITHOUT CAUSAL TRAINING!!!
- ti mas zdj 8*8*8*10 koordinat kot input za attention, torej (W*H*Z*T, 4) veliko matriko query, key je (W*H*Z, 4) in values (W*H*Z, 1)



TODO:
- check kko se generira dataset in keri so training in keri test indexi
- how to correctly rescale
- do i need log scale, check
- you should scale ic na same scale kt je tvoj ceu sequenece


3d volume rendering tools (4d)
- slicer 3d (lhko allegendly delas s 4d podakti, medical data, ti mors sam exportat v pravem formatu)
- vpt but only one time sequnce
- open3d not sure ce ima za voxle al je sam za grid aka mesh

