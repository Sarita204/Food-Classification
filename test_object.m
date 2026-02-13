%% Try the Newly Trained Classifier on Test Images
% You can now apply the newly trained classifier to categorize new images.
clc
clear all;
close all
load imageSize.mat
load net.mat
load classifier.mat
[file,path]=uigetfile('*.*','Load IMAGE');
str=strcat(path,file);
newImage = imread(str);
figure,imshow(newImage)
% Create augmentedImageDatastore to automatically resize the image when
% image features are extracted using activations.
ds = augmentedImageDatastore(imageSize, newImage, 'ColorPreprocessing', 'gray2rgb');
featureLayer = 'fc1000';
% Extract image features using the CNN
imageFeatures = activations(net, ds, featureLayer, 'OutputAs', 'columns');
%%

% Make a prediction using the classifier
label = predict(classifier, imageFeatures, 'ObservationsIn', 'columns');
fprintf('\n')
fprintf('THE OBJECT IS LABELLED AS  : %s %s %s \n ',label)
