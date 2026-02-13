function net = resnet50()
% RESNET50 A pretrained ResNet-50 convolutional neural network
%
% net = RESNET50() returns a pretrained ResNet-50 model that has been trained
% on the ImageNet data set. The output net is a DAGNetwork object.
%
% This function requires the <a href="matlab:helpview(fullfile(docroot,'toolbox','nnet','nnet.map'),'resnet50')">Neural Network Toolbox Model for ResNet-50 Network</a>.
%
% References
% ----------
% - He, Kaiming, Zhang, Xiangyu, Ren, Shaoqing, Sun, Jian. 
%   "Deep Residual Learning for Image Recognition." In Proceedings of the 
%   IEEE conference on computer vision and pattern recognition, pp. 770-778. 2016.
 

% Check if support package is installed
breadcrumbFile = 'nnet.internal.cnn.supportpackages.IsResNet50Installed';
fullPath = which(breadcrumbFile);

if isempty(fullPath)
    name     = 'Neural Network Toolbox Model for ResNet-50 Network';
    basecode = 'RESNET50';
    
    error(message('nnet_cnn:supportpackages:NotInstalled', mfilename, name, basecode));
else
    pattern = fullfile(filesep, '+nnet','+internal','+cnn','+supportpackages','IsResNet50Installed.m');
    idx     = strfind(fullPath, pattern);
    matfile = fullfile(fullPath(1:idx), 'data', 'resnet50.mat');
    data    = load(matfile);
    net     = data.resnet50;
end
