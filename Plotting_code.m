%% Load data and model
clc; clear; close all;
load models.mat  % must contain GPR and TRAIN table

% --- Settings ---
featIdx = [1 2 3];    % Feature columns
targetIdx = 4;        % Target column
featNames = TRAIN.Properties.VariableNames(featIdx);
targetName = TRAIN.Properties.VariableNames{targetIdx};

% --- Data extraction ---
Xtbl   = TRAIN(:, featIdx);        % predictors (table format)
yTrue  = table2array(TRAIN(:, targetIdx));

% --- Model prediction ---
yFit = GPR.predictFcn(Xtbl);

% --- Error metrics ---
resid = yTrue - yFit;
RMSE  = sqrt(mean(resid.^2));
R2    = 1 - sum((yTrue - yFit).^2) / sum((yTrue - mean(yTrue)).^2);

fprintf('RMSE = %.4f, R^2 = %.4f\n', RMSE, R2);

% --- Convert to numeric for plotting ---
X = table2array(Xtbl);

% --- Ranges for plotting ---
x1 = linspace(min(X(:,1)), max(X(:,1)), 50);
x2 = linspace(min(X(:,2)), max(X(:,2)), 50);
x3 = linspace(min(X(:,3)), max(X(:,3)), 50);

% --- Fixed values for slices ---
x1_fix = 2.5;
x2_fix = 1;
x3_fix = 15;

% --- Find global maximum across all three variables ---
[X1_all, X2_all, X3_all] = ndgrid(x1, x2, x3);
tblAll = array2table([X1_all(:), X2_all(:), X3_all(:)], 'VariableNames', featNames);
Y_all = GPR.predictFcn(tblAll);
[YmaxGlobal, idxGlobal] = max(Y_all);
bestX1 = X1_all(idxGlobal);
bestX2 = X2_all(idxGlobal);
bestX3 = X3_all(idxGlobal);

fprintf('\n=== Global Optimum (Predicted Maximum) ===\n');
fprintf('%s = %.3f\n%s = %.3f\n%s = %.3f\n%s = %.3f\n', ...
    featNames{1}, bestX1, featNames{2}, bestX2, featNames{3}, bestX3, targetName, YmaxGlobal);

% --- Plot all subfigures ---
figure('Name','GPR Predicted Surfaces','Position',[100 100 1600 500]);

%% --- 1st variable fixed: vary 2 & 3 ---
[X2, X3] = meshgrid(x2, x3);
tempTbl = array2table([x1_fix*ones(numel(X2),1), X2(:), X3(:)], 'VariableNames', featNames);
Ypred = GPR.predictFcn(tempTbl);
Ypred = reshape(Ypred, size(X2));

subplot(1,3,1);
surf(X2, X3, Ypred);
xlabel(featNames{2}); ylabel(featNames{3}); zlabel(targetName);

 shading interp; colorbar; grid on; view(45,30);

% mark local max
[maxVal, maxIdx] = max(Ypred(:));
maxX2 = X2(maxIdx); maxX3 = X3(maxIdx);
hold on;
plot3(maxX2, maxX3, maxVal, 'ro', 'MarkerFaceColor','r');
text(maxX2, maxX3, maxVal, sprintf('Local max = %.2f', maxVal), ...
    'VerticalAlignment','bottom','HorizontalAlignment','left','FontWeight','bold','Color','r');

% mark global optimum if slice passes through it
if abs(x1_fix - bestX1) < (range(x1)/10)
    plot3(bestX2, bestX3, YmaxGlobal, 'go', 'MarkerFaceColor','g');
    text(bestX2, bestX3, YmaxGlobal, sprintf('Global optimum = %.2f', YmaxGlobal), ...
        'VerticalAlignment','top','HorizontalAlignment','left','FontWeight','bold','Color','g');
end

%% --- 2nd variable fixed: vary 1 & 3 ---
[X1, X3] = meshgrid(x1, x3);
tempTbl = array2table([X1(:), x2_fix*ones(numel(X1),1), X3(:)], 'VariableNames', featNames);
Ypred = GPR.predictFcn(tempTbl);
Ypred = reshape(Ypred, size(X1));

subplot(1,3,2);
surf(X1, X3, Ypred);
xlabel(featNames{1}); ylabel(featNames{3}); zlabel(targetName);
% 
 shading interp; colorbar; grid on; view(45,30);

[maxVal, maxIdx] = max(Ypred(:));
maxX1 = X1(maxIdx); maxX3 = X3(maxIdx);
hold on;
plot3(maxX1, maxX3, maxVal, 'ro', 'MarkerFaceColor','r');
text(maxX1, maxX3, maxVal, sprintf('Local max = %.2f', maxVal) , ...
    'VerticalAlignment','bottom','HorizontalAlignment','left','FontWeight','bold','Color','r');

if abs(x2_fix - bestX2) < (range(x2)/10)
    plot3(bestX1, bestX3, YmaxGlobal, 'go', 'MarkerFaceColor','g');
    text(bestX1, bestX3, YmaxGlobal, sprintf('Global optimum = %.2f', YmaxGlobal), ...
        'VerticalAlignment','top','HorizontalAlignment','left','FontWeight','bold','Color','g');
end

%% --- 3rd variable fixed: vary 1 & 2 ---
[X1, X2] = meshgrid(x1, x2);
tempTbl = array2table([X1(:), X2(:), x3_fix*ones(numel(X1),1)], 'VariableNames', featNames);
Ypred = GPR.predictFcn(tempTbl);
Ypred = reshape(Ypred, size(X1));

subplot(1,3,3);
surf(X1, X2, Ypred);
xlabel(featNames{1}); ylabel(featNames{2}); zlabel(targetName);

shading interp; colorbar; grid on; view(45,30);

[maxVal, maxIdx] = max(Ypred(:));
maxX1 = X1(maxIdx); maxX2 = X2(maxIdx);
hold on;
plot3(maxX1, maxX2, maxVal, 'ro', 'MarkerFaceColor','r');
text(maxX1, maxX2, maxVal, sprintf('Local max = %.2f', maxVal), ...
    'VerticalAlignment','bottom','HorizontalAlignment','left','FontWeight','bold','Color','r');

if abs(x3_fix - bestX3) < (range(x3)/10)
    plot3(bestX1, bestX2, YmaxGlobal, 'go', 'MarkerFaceColor','g');
    text(bestX1, bestX2, YmaxGlobal, sprintf('Global optimum = %.2f', YmaxGlobal), ...
        'VerticalAlignment','top','HorizontalAlignment','left','FontWeight','bold','Color','g');
end

