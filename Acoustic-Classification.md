## mfcc

max naïve mfcc approach sucks balls:
```
$ time python classify_audio.py -m sgd mfcc-balanced-afp.csv
[ 0.40970869  0.41252678  0.42546434  0.44636586  0.42490779  0.42354292
  0.37306478  0.40916098  0.40798784  0.39267383]
               Anal Facial Pussy_Licking
           Anal [373413   2467 433120]
         Facial [172624   4592 468732]
  Pussy_Licking [244961   3623 560416]
```

and

```
% time python classify_audio.py -m sgd mfcc-balanced.csv
[ 0.18959065  0.13426409  0.17796772  0.18358796  0.14414736  0.17415207
  0.17473066  0.1989108   0.0826757   0.22021449]
               Anal Blowjob Deep_Throat Face_Fuck Facial Pussy_Licking Spanking
           Anal [ 62502 573590  26959   4508  52106  89335      0]
        Blowjob [ 28876 548423  21043   8805  96888 104965      0]
    Deep_Throat [ 38051 559739  22062   9818  74237 105542      0]
      Face_Fuck [ 29929 359763  19318   5262  53484  53442      0]
         Facial [ 17807 430687  13014   5621  83278  95541      0]
  Pussy_Licking [ 33780 522863  16879   5398  74496 155584      0]
       Spanking [ 12976 176326   6728   1471  23447  24723      0]
```

this is with (randomly) balancing the classes somewhat. otherwise we get:

```
% time python classify_audio.py -m sgd mfcc.csv
[ 0.74432397  0.74432397  0.74432397  0.74432397  0.74432397  0.74432397
  0.74432352  0.74432352  0.74432483  0.74432614]
        Blowjob Deep_Throat     Facial
Blowjob [[4236956       0       0]
Deep_Throat [ 809449       0       0]
Facial [ 645948       0       0]]
```

hmm, RF does *much* better, but the accuracy is still weird. <s>how is `cross_val_score` computed for multi-class? maybe switch to using `KFoldStratified` so you can dump the confusion matrices for those runs as well? takes wayyyy longer</s>. RF is almost certainly just overfitting the data, hence, bad CV results good confusion matrix results (since i'm just training on everything).

```
% time python classify_audio.py -m rf mfcc-balanced-afp.csv
[ 0.44522185  0.44960357  0.46888403  0.45565936  0.49582809  0.46227611
  0.48149473  0.48564235  0.44719825  0.44813908]
               Anal Facial Pussy_Licking
           Anal [804870   1612   2518]
         Facial [  7974 635596   2378]
  Pussy_Licking [  9730   4717 794553]
real 1801.08
```

RF w/ librosa mfcc:

```
% time python classify_audio.py -m rf mfcc-librosa-balanced.csv
[ 0.54570039  0.55262236  0.55625928  0.56614587  0.564044    0.56243256
  0.57014741  0.55131439  0.67825514  0.8868337 ]
               Blowjob Deep_Throat Facial
        Blowjob [347540   1049    113]
    Deep_Throat [  4490 198453     83]
         Facial [  1818    370 159735]
```

hooray!

### ideas
* **if we average/smooth/bucketize the individual feature vectors? could use better models**, but these results are shite.
* maybe the beginning/end of the tagged sections aren't representative? only take the time in the middle?
* try only with the same performers?
* http://dsp.stackexchange.com/questions/14322/detection-of-wobbling-sound-with-rising-notes/14984#14984
* <s>[way more features?](http://bmcfee.github.io/librosa/feature.html)</s>

## librosa features

better, but still only getting a 10-15% improvement over random guessing. the confusion matrix results are misleading, and probably due to overfitting of the random forest classifier (see much worse CV accuracy results)

```
% time python classify_audio.py -m lr librosa-all-bdf-balanced.csv
[ 0.33489078  0.39692398  0.35195172  0.36489828  0.42760635  0.36201694
  0.33840164  0.41806678  0.46539472  0.38826049]
               Blowjob Deep_Throat Facial
        Blowjob [115626  53741  30633]
    Deep_Throat [85603 67022 21896]
         Facial [67427 36074 35629]
% time python classify_audio.py -m rf librosa-all-bdf-balanced.csv
[ 0.37534556  0.36359389  0.35956391  0.37827314  0.39622311  0.38421104
  0.38483403  0.41347221  0.36382751  0.39881242]
               Blowjob Deep_Throat Facial
        Blowjob [199015    817    168]
    Deep_Throat [  2176 172231    114]
         Facial [  1017    584 137529]
```

hmm RF does much better when it isn't balanced... but i'm assuming this is bc it's (1) overfitting and (2) taking advantage of the fact that just guessing blowjob you'll usually be right:

```
% time python classify_audio.py -m rf librosa-all-bdf.csv
[ 0.73374812  0.72601544  0.69210069  0.70005953  0.73117727  0.69426165
  0.67578345  0.68690625  0.71055443  0.67708554]
               Blowjob Deep_Throat Facial
        Blowjob [912273    367     19]
    Deep_Throat [ 16460 158035     26]
         Facial [  7382     96 131652]
```

yeah, definitely that. see the accuracy being better here when it's (likely) just always picking blowjob:
```
% time python classify_audio.py -m sgd librosa-all-bdf.csv
[ 0.74422663  0.7442327   0.7442327   0.7442327   0.7442327   0.7442327
  0.7442327   0.7442327   0.7442327   0.74423061]
               Blowjob Deep_Throat Facial
        Blowjob [912659      0      0]
    Deep_Throat [174521      0      0]
         Facial [139130      0      0]
```

and just blowjob vs. facial:

```
% time python classify_audio.py -m rf librosa-all-bf-balanced.csv&& time python classify_audio.py -m lr librosa-all-bf-balanced.csv && time python classify_audio.py -m sgd librosa-all-bf-balanced.csv
[ 0.61424822  0.58980332  0.6145431   0.60413411  0.6202931   0.59900333
  0.62613157  0.63845723  0.5953764   0.60510719]

               Blowjob Facial
        Blowjob [199795    205]
         Facial [  2950 136180]
[ 0.47521599  0.54686993  0.55898918  0.51953528  0.54858019  0.51817887
  0.53262761  0.55981482  0.55863533  0.46144546]
               Blowjob Facial
        Blowjob [112498  87502]
         Facial [60622 78508]
[ 0.58968537  0.58992127  0.58974435  0.58974435  0.58974435  0.58974435
  0.59183794  0.59263409  0.59036358  0.59009819]
               Blowjob Facial
        Blowjob [199998      2]
         Facial [138200    930]
```

even worse. ~5-10% improvement over random guessing.

### ideas
* **feature selection should help since i'm really just shooting in the dark here**
* i could still not have enough samples. i imagine these problems 

# RNN