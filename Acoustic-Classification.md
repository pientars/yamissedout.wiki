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

hmm, RF does *much* better, but the accuracy is still weird. how is `cross_val_score` computed for multi-class? maybe switch to using `KFoldStratified` so you can dump the confusion matrices for those runs as well? takes wayyyy longer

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
* if we average/smooth/bucketize the individual feature vectors? could use better models, but these results are shite.
* maybe the beginning/end of the tagged sections aren't representative? only take the time in the middle?
* try only with the same performers?
* http://dsp.stackexchange.com/questions/14322/detection-of-wobbling-sound-with-rising-notes/14984#14984
* [way more features?](http://bmcfee.github.io/librosa/feature.html)

# RNN