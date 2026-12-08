to_detect/ - raw images to run the detector on
==============================================

25 unedited dataset photos, named leaf_01 ... leaf_25 so the filename does not
give the answer away. answers.csv holds the truth for each one.

Run it
------
    .venv\Scripts\python detect.py to_detect --out to_detect\_detected --no-show

Use --out. Without it detect.py writes into test\, which holds the curated
examples the web page shows, and would overwrite them.

Or open http://127.0.0.1:8000 (start it with `.venv\Scripts\python app.py`) and
drag any of these onto the page.

Score it
--------
    .venv\Scripts\python to_detect\check.py

What is in here
---------------
    6  healthy
    6  algal leaf
    6  brown blight
    6  tea mosquito bug
    1  not a tea leaf at all (leaf_25: grass and soil)

How much this proves - read this before quoting a score
-------------------------------------------------------
This is a demonstration set, not a benchmark. Three of the four classes were
part of training:

  healthy, algal leaf, brown blight
      Every photo of these in the dataset was used to train the model - 74, 113
      and 113 of them. There are no unseen ones to put here. The model has seen
      these exact images, so it gets them right, and that says nothing about a
      leaf it has never met.

  tea mosquito bug
      These six are files 1501+, which the training run never read. But the
      dataset is 1,500 leaves photographed and then written out nine times
      each, so the *leaf* behind each image was trained on even though the file
      was not. Better than nothing, still not a holdout.

  leaf_25
      Genuinely unseen, and not a tea leaf: a photo of grass and soil that was
      excluded from the dataset. The model has no "none of these" answer, so it
      picks a disease - algal leaf, 91.7% confident. That is the honest failure
      mode of any classifier with a fixed class list.

For the real number - every image judged by a model that never saw that leaf -
use the cross-validation in runs\<arch>\cv_metrics.json, not this folder.

To get a true holdout, leaves would have to be set aside before training and
the model retrained without them.
