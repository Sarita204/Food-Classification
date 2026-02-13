%% CLEANING 
clc;
clear all;
close all;
warning off all;
%% Overview  of what is been done 
% CNN can learn  detailed  feature from a wide range of images.  
% feature extractor.In this work we have utilized 
%  With CNN features we use multi svm  to 
% train trhe classifier the main differncce here is instead of using feature extraction 
% in general we use CNN to derive the same features 
 

%% Dataset 
% data is placed in a folder called as 101_ObjectCategories
% inside the folder contains several other  objects 
 Dataset = fullfile(strcat(pwd,'/','101_ObjectCategories'));
% providing the path of the data 
%% Load Images
% Instead of operating on all of the images we can choose any specific 
% 5 objects as it will be time consuming we use 
% airplanes , cup,laptop,camera,chair % The image category
% classifier will be trained to distinguish amongst these   categories.
object = {'cannoli', 'apple_pie'};
% define new objects if needed in the bracket 
%% STORING IMAGES REQUIEED IN SEPERATE DATASET
% Use ImageDatastore function to manage the data.Here only image location will be 
% styored not the image values  for the respective object so as to efficidntly utilize memory 
 % label is been crezted for all images with the foldernames 
data_storage = imageDatastore(fullfile(Dataset, object), 'LabelSource', 'foldernames');
disp('----Displaying information of data storage---')
fprintf('\n')
disp(data_storage)
whos data_storage
fprintf('\n')
 

%% Summarize image categories 
% The variable data_storage now contains  all images specified by object 
% category and also the labels associated with each image. 
return_count = countEachLabel(data_storage);
disp('----Displaying total count of images ---')
fprintf('\n')
disp(return_count)
fprintf('\n')
 
%% Adjusting images for unequality 
%  As each category have unequal images we need to 
% adjust the dataset because we need to split training and testing ration 
% for that case to define the value if all folders consist of similar set of images 
% the splitting can be efficient or else some objects would have more training 
% and less testing

Count_used = min(return_count{:,2}); % determine the smallest amount of images in a category
disp('----Displaying minimum count of images to be considered ---')
fprintf('\n')
disp(Count_used)
fprintf('\n')
% Use splitEachLabel method to trim the set.
%%  SEPERATE TRAINING AND TESTING SET 
% Separate the data sets into training and validation data. 
% here we  Pick 25% of images from each objects as training and rest for
% validation. And these are randomly picked due to the calling of randomize
data_storage = splitEachLabel(data_storage, Count_used, 'randomize');
[trainingSet, validationSet] = splitEachLabel(data_storage, 0.25, 'randomize');
testSet=validationSet ;  
disp('----Displaying data storage after splitting  ---')
fprintf('\n')
disp(data_storage)
whos data_storage
fprintf('\n')
 %% AQUIRING FIRST IMAGE FOR DISPLAY OPTION 
{'cannoli', 'apple_pie'};
% Find the first instance of an image for each category
cannoli = find(trainingSet.Labels == 'cannoli', 1);
apple_pie = find(trainingSet.Labels == 'apple_pie', 1);
 
 

% figure
figure,subplot(2,1,1);
imshow(readimage(trainingSet,cannoli)),title('cannoli ')
subplot(2,1,2);
imshow(readimage(trainingSet,apple_pie)),title('apple_pie')
 
 
%% Create a Visual Vocabulary
% Create a Visual Vocabulary and Train an Image Category Classifier
% Bag of words is a technique adapted to computer vision   
% Since images do not actually contain discrete words, we create  
% function to create vocalbulary words  
vcocabulary_creation = bagOfFeatures(trainingSet);
img = readimage(data_storage, 1);
featureVector = encode(vcocabulary_creation, img);
% Plot the histogram of visual word occurrences
figure
bar(featureVector)
title('  word occurrences')
xlabel('  word index')
ylabel('Frequency of occurrence')
 %% Classifier part 
% Encoded information are fed from into a classifier training  

categoryClassifier = trainImageCategoryClassifier(trainingSet, vcocabulary_creation);
% create confusion matrx to predict the accuracy 
confMatrix = evaluate(categoryClassifier, trainingSet);
%% Evaluating validation data set 
%  We need to  evaluate the classifier  by using those data 
% sets which are not used during the training. 
% This matrix becomes an indicator of classifier performance 
confMatrix = evaluate(categoryClassifier, validationSet);

% Compute average accuracy
acc=mean(diag(confMatrix))*100;
disp('----Accuracy Using non CNN features  ---')
fprintf('\n')
disp(acc)
fprintf('\n')
 

%% -----------------
% Notice that each set now has exactly the same number of images.
countEachLabel(data_storage)

%%   Network initialization  and visualizing 
 
% Load CNN network
net = resnet50();
% Visualize the first section of the network. 
% figure
% plot(net)
% title('First section of ResNet-50')
% set(gca,'YLim',[150 170]);
% The first layer deis the  input dimensions and  each CNN  will have 
% different input size requirements.
% our method uses 224-by-224-by-3 due to the size of the image .
% Inspect the first layer
net.Layers(1)
net.Layers(end) % last layer 
% Number of class names for ImageNet classification task in the layers 
numel(net.Layers(end).ClassNames)
 
%% Pre-process Images For CNN
 % Create data storge from training and test sets  with  resized paprameter
imageSize = net.Layers(1).InputSize;
save imageSize.mat imageSize
modifiedTrainingSet = augmentedImageDatastore(imageSize, trainingSet, 'ColorPreprocessing', 'gray2rgb');
modifiedTestSet = augmentedImageDatastore(imageSize, testSet, 'ColorPreprocessing', 'gray2rgb');
% set any other process to be carried out 
%% Extract Training Features Using CNN
% the structure of CNN is such that CNN develops a activation proptocol for
% each layer for an image input , but there are only certain layers that
% correspond to feature extraction which are basic in nature 
% CNN starting layers corrspond to feature extraction 
% suitable for image feature extraction. The layers at the beginning of the
% network capture basic image features 

% Get the network weights for the second convolutional layer
w1 = net.Layers(2).Weights;

% Scale and resize the weights for visualization
w1 = mat2gray(w1);
w1 = imresize(w1,5); 

% Display network weights. T 
figure
montage(w1)
title('First convolutional layer weights')
 
%% Extract features from  deeper layers
% First layer of the network has learned filters for
% capturing blob and edge features.In net the layer is named as 
% as 'fc1000'.  
featureLayer = 'fc1000';
trainingFeatures = activations(net, modifiedTrainingSet, featureLayer, ...
    'MiniBatchSize', 32, 'OutputAs', 'columns');

% here  the 'MiniBatchSize' is set 32 so that  CNN and image data fit 
% into CPU memory. In case CPU runs out of memory  lower the value 32 
% And outpus are labelled as column to ensure
%  it could  speed-up the  testing.

%% Train Classifier Using CNN Features
% Next, use the CNN image features to train classifier.Learnong 
% Parameter is  set  to Linear so as to  speed-up the training when 
% working with high-dimensional CNN feature
% Get training labels from the trainingSet
trainingLabels = trainingSet.Labels;
classifier = fitcecoc(trainingFeatures, trainingLabels, ...
    'Learners', 'Linear', 'Coding', 'onevsall', 'ObservationsIn', 'columns');
save classifier.mat classifier;
%% Evaluate Classifier
% Extract test features using the CNN
testFeatures = activations(net, modifiedTestSet, featureLayer, ...
    'MiniBatchSize', 32, 'OutputAs', 'columns');
% Pass CNN image features to trained classifier
predictedLabels = predict(classifier, testFeatures, 'ObservationsIn', 'columns');
% Get the known labels
testLabels = testSet.Labels;
% Tabulate the results using a confusion matrix.
confMat = confusionmat(testLabels, predictedLabels);
% Convert confusion matrix into percentage form
confMat = bsxfun(@rdivide,confMat,sum(confMat,2))
 % Display the mean accuracy
acc_cnn=(mean(diag(confMat))*100);
disp('----Accuracy using CNN features  ---')
fprintf('\n')
disp(acc_cnn)
fprintf('\n')
 save net.mat net 