clc
clear
close all

%% CV partition

data = readtable("slt_student_classification.xlsx");

rng(42); % Set random seed for reproducibility
y = strcmp(string(data.Sex), "M"); % Binary response: 1 for M, 0 for F
K = 5;
cvp = cvpartition(y, "KFold", K, "Stratify", true);

save("cv_partition.mat", "cvp", "K", "y");

%% Logistic Regression


% Load shared CV partition

load("cv_partition.mat", "cvp", "K", "y");

featureNames = ["Height_cm", "Weight_kg", ...
                "Analysis_1A", "Analysis_2B", ...
                "Geometry_Algebra", "Physics_1A"];

nFeatures = numel(featureNames);
aucTrain = zeros(nFeatures, 1);
aucCV    = zeros(nFeatures, 1);

rocTrain = cell(nFeatures, 3); % {FPR, TPR, AUC}
rocCV    = cell(nFeatures, 3); % {FPR, TPR, AUC}

for j = 1:nFeatures
    x = data.(featureNames(j));

    % Fit logistic regression on the full dataset (training set evaluation)
    mdlFull = fitglm(x, y, "Distribution", "binomial", "Link", "logit");
    scoresTrain = predict(mdlFull, x);

    [fprTr, tprTr, ~, aucTr] = perfcurve(y, scoresTrain, true);
    aucTrain(j) = aucTr;
    rocTrain{j, 1} = fprTr;
    rocTrain{j, 2} = tprTr;
    rocTrain{j, 3} = aucTr;

    % Out-of-fold cross-validation predictions
    scoresCV = zeros(numel(y), 1);
    for k = 1:K
        trIdx = training(cvp, k);
        teIdx = test(cvp, k);

        mdlFold = fitglm(x(trIdx), y(trIdx), "Distribution", "binomial", "Link", "logit");
        scoresCV(teIdx) = predict(mdlFold, x(teIdx));
    end

    [fprCv, tprCv, ~, aucCvVal] = perfcurve(y, scoresCV, true);
    aucCV(j) = aucCvVal;
    rocCV{j, 1} = fprCv;
    rocCV{j, 2} = tprCv;
    rocCV{j, 3} = aucCvVal;
end

rocTrainLR = rocTrain;
rocCVLR    = rocCV;

% Summary table of single-feature AUC
resultsLR = table(featureNames(:), aucTrain, aucCV, ...
    'VariableNames', {'Feature', 'AUC_Train', 'AUC_CV'});
disp(resultsLR);

% Plot ROC curves on full data (training set)
figure(1);
hold on; grid on;
for j = 1:nFeatures
    plot(rocTrain{j, 1}, rocTrain{j, 2}, "LineWidth", 1.5, ...
        "DisplayName", sprintf("%s (AUC = %.3f)", featureNames(j), aucTrain(j)));
end
plot([0 1], [0 1], "k--", "DisplayName", "Random classifier");
xlabel("False Positive Rate");
ylabel("True Positive Rate");
title("Logistic Regression - Single-Feature ROC (Training Set)");
legend("Interpreter", "none", "Location", "southeast");
hold off;

% Plot ROC curves via cross-validation
figure(2);
hold on; grid on;
for j = 1:nFeatures
    plot(rocCV{j, 1}, rocCV{j, 2}, "LineWidth", 1.5, ...
        "DisplayName", sprintf("%s (AUC = %.3f)", featureNames(j), aucCV(j)));
end
plot([0 1], [0 1], "k--", "DisplayName", "Random classifier");
xlabel("False Positive Rate");
ylabel("True Positive Rate");
title(sprintf("Logistic Regression - Single-Feature ROC (%d-Fold Stratified CV)", K));
legend("Interpreter", "none", "Location", "southeast");
hold off;

%% Support vector classfier

nFeatures = numel(featureNames);
aucTrain = zeros(nFeatures, 1);
aucCV    = zeros(nFeatures, 1);

rocTrain = cell(nFeatures, 3); % {FPR, TPR, AUC}
rocCV    = cell(nFeatures, 3); % {FPR, TPR, AUC}

% Linear SVC configuration
kernelFn = "linear";
boxConstraint = 1;

for j = 1:nFeatures
    x = data.(featureNames(j));

    % Standardize feature for full-data fit (training set evaluation)
    muFull = mean(x);
    sigFull = std(x);
    if sigFull == 0
        sigFull = 1;
    end
    xTrainStd = (x - muFull) / sigFull;

    mdlFull = fitcsvm(xTrainStd, y, ...
        "KernelFunction", kernelFn, ...
        "BoxConstraint", boxConstraint, ...
        "ClassNames", [false; true]);
    [~, scoresTrain] = predict(mdlFull, xTrainStd);

    [fprTr, tprTr, ~, aucTr] = perfcurve(y, scoresTrain(:, 2), true);
    aucTrain(j) = aucTr;
    rocTrain{j, 1} = fprTr;
    rocTrain{j, 2} = tprTr;
    rocTrain{j, 3} = aucTr;

    % Out-of-fold cross-validation predictions (standardize within each fold)
    scoresCV = zeros(numel(y), 1);
    for k = 1:K
        trIdx = training(cvp, k);
        teIdx = test(cvp, k);

        xTr = x(trIdx);
        xTe = x(teIdx);

        muFold = mean(xTr);
        sigFold = std(xTr);
        if sigFold == 0
            sigFold = 1;
        end

        xTrStd = (xTr - muFold) / sigFold;
        xTeStd = (xTe - muFold) / sigFold;

        mdlFold = fitcsvm(xTrStd, y(trIdx), ...
            "KernelFunction", kernelFn, ...
            "BoxConstraint", boxConstraint, ...
            "ClassNames", [false; true]);
        [~, scFold] = predict(mdlFold, xTeStd);
        scoresCV(teIdx) = scFold(:, 2);
    end

    [fprCv, tprCv, ~, aucCvVal] = perfcurve(y, scoresCV, true);
    aucCV(j) = aucCvVal;
    rocCV{j, 1} = fprCv;
    rocCV{j, 2} = tprCv;
    rocCV{j, 3} = aucCvVal;
end

rocTrainSVC = rocTrain;
rocCVSVC    = rocCV;

% Summary table of single-feature AUC
resultsSVC = table(featureNames(:), aucTrain, aucCV, ...
    'VariableNames', {'Feature', 'AUC_Train', 'AUC_CV'});
disp(resultsSVC);

% Plot ROC curves on full data (training set)
figure;
hold on; grid on;
for j = 1:nFeatures
    plot(rocTrain{j, 1}, rocTrain{j, 2}, "LineWidth", 1.5, ...
        "DisplayName", sprintf("%s (AUC = %.3f)", featureNames(j), aucTrain(j)));
end
plot([0 1], [0 1], "k--", "DisplayName", "Random classifier");
xlabel("False Positive Rate");
ylabel("True Positive Rate");
title("Support Vector Classifier - Single-Feature ROC (Training Set)");
legend("Interpreter", "none", "Location", "southeast");
hold off;

% Plot ROC curves via cross-validation
figure;
hold on; grid on;
for j = 1:nFeatures
    plot(rocCV{j, 1}, rocCV{j, 2}, "LineWidth", 1.5, ...
        "DisplayName", sprintf("%s (AUC = %.3f)", featureNames(j), aucCV(j)));
end
plot([0 1], [0 1], "k--", "DisplayName", "Random classifier");
xlabel("False Positive Rate");
ylabel("True Positive Rate");
title(sprintf("Support Vector Classifier (Linear) - Single-Feature ROC (%d-Fold Stratified CV)", K));
legend("Interpreter", "none", "Location", "southeast");
hold off;

%% Random forest

rng(42);

nFeatures = numel(featureNames);
aucTrainRF = zeros(nFeatures, 1);
aucCVRF    = zeros(nFeatures, 1);

rocTrainRF = cell(nFeatures, 3);
rocCVRF    = cell(nFeatures, 3);

nTreesRF = 100;

for j = 1:nFeatures
    x = data.(featureNames(j));

    % Fit Random Forest on full dataset
    rng(42);
    mdlFull = TreeBagger(nTreesRF, x, y, ...
        "Method", "classification", ...
        "NumPredictorsToSample", "all", ...
        "MinLeafSize", 5);
    [~, postFull] = predict(mdlFull, x);
    posIdxFull = find(strcmp(mdlFull.ClassNames, "1"));
    if isempty(posIdxFull)
        posIdxFull = 2;
    end
    scoresTrain = postFull(:, posIdxFull);

    [fprTr, tprTr, ~, aucTr] = perfcurve(y, scoresTrain, true);
    aucTrainRF(j) = aucTr;
    rocTrainRF{j, 1} = fprTr;
    rocTrainRF{j, 2} = tprTr;
    rocTrainRF{j, 3} = aucTr;

    % Out-of-fold cross-validation predictions
    scoresCV = zeros(numel(y), 1);
    for k = 1:K
        trIdx = training(cvp, k);
        teIdx = test(cvp, k);

        rng(42);
        mdlFold = TreeBagger(nTreesRF, x(trIdx), y(trIdx), ...
            "Method", "classification", ...
            "NumPredictorsToSample", "all", ...
            "MinLeafSize", 5);
        [~, postFold] = predict(mdlFold, x(teIdx));
        posIdxFold = find(strcmp(mdlFold.ClassNames, "1"));
        if isempty(posIdxFold)
            posIdxFold = 2;
        end
        scoresCV(teIdx) = postFold(:, posIdxFold);
    end

    [fprCv, tprCv, ~, aucCvVal] = perfcurve(y, scoresCV, true);
    aucCVRF(j) = aucCvVal;
    rocCVRF{j, 1} = fprCv;
    rocCVRF{j, 2} = tprCv;
    rocCVRF{j, 3} = aucCvVal;
end

resultsRF = table(featureNames(:), aucTrainRF, aucCVRF, ...
    'VariableNames', {'Feature', 'AUC_Train', 'AUC_CV'});
disp(resultsRF);

figure;
hold on; grid on;
for j = 1:nFeatures
    plot(rocCVRF{j, 1}, rocCVRF{j, 2}, "LineWidth", 1.5, ...
        "DisplayName", sprintf("%s (AUC = %.3f)", featureNames(j), aucCVRF(j)));
end
plot([0 1], [0 1], "k--", "DisplayName", "Random classifier");
xlabel("False Positive Rate");
ylabel("True Positive Rate");
title(sprintf("Random Forest - Single-Feature ROC (%d-Fold Stratified CV)", K));
legend("Interpreter", "none", "Location", "southeast");
hold off;



%% Final ROC comparison on Weight_kg (Logistic Regression, Linear SVC, Random Forest)

rng(42);

x = data.Weight_kg;
modelNames = ["Logistic Regression", "Linear SVC", "Random Forest"];
nModels = numel(modelNames);

rocTrAll = cell(nModels, 3); % {FPR, TPR, AUC}
rocCvAll = cell(nModels, 3); % {FPR, TPR, AUC}

% Standardize on full data (for Linear SVC on training set)
muFull = mean(x);
sigFull = std(x);
if sigFull == 0, sigFull = 1; end
xFullStd = (x - muFull) / sigFull;

% 1. Logistic Regression
mdlLR = fitglm(x, y, "Distribution", "binomial", "Link", "logit");
scTr = predict(mdlLR, x);
[rocTrAll{1,1}, rocTrAll{1,2}, ~, rocTrAll{1,3}] = perfcurve(y, scTr, true);

scCv = zeros(numel(y), 1);
for k = 1:K
    trIdx = training(cvp, k); teIdx = test(cvp, k);
    m = fitglm(x(trIdx), y(trIdx), "Distribution", "binomial", "Link", "logit");
    scCv(teIdx) = predict(m, x(teIdx));
end
[rocCvAll{1,1}, rocCvAll{1,2}, ~, rocCvAll{1,3}] = perfcurve(y, scCv, true);

% 2. Linear SVC
mdlSVC = fitcsvm(xFullStd, y, "KernelFunction", "linear", "BoxConstraint", 1, "ClassNames", [false; true]);
[~, scTr] = predict(mdlSVC, xFullStd);
[rocTrAll{2,1}, rocTrAll{2,2}, ~, rocTrAll{2,3}] = perfcurve(y, scTr(:, 2), true);

scCv = zeros(numel(y), 1);
for k = 1:K
    trIdx = training(cvp, k); teIdx = test(cvp, k);
    muF = mean(x(trIdx)); sigF = std(x(trIdx)); if sigF == 0, sigF = 1; end
    m = fitcsvm((x(trIdx)-muF)/sigF, y(trIdx), "KernelFunction", "linear", "BoxConstraint", 1, "ClassNames", [false; true]);
    [~, sc] = predict(m, (x(teIdx)-muF)/sigF);
    scCv(teIdx) = sc(:, 2);
end
[rocCvAll{2,1}, rocCvAll{2,2}, ~, rocCvAll{2,3}] = perfcurve(y, scCv, true);

% 3. Random Forest
rng(42);
mdlRF = TreeBagger(100, x, y, "Method", "classification", "NumPredictorsToSample", "all", "MinLeafSize", 5);
[~, postTr] = predict(mdlRF, x);
posIdx = find(strcmp(mdlRF.ClassNames, "1")); if isempty(posIdx), posIdx = 2; end
[rocTrAll{3,1}, rocTrAll{3,2}, ~, rocTrAll{3,3}] = perfcurve(y, postTr(:, posIdx), true);

scCv = zeros(numel(y), 1);
for k = 1:K
    trIdx = training(cvp, k); teIdx = test(cvp, k);
    rng(42);
    m = TreeBagger(100, x(trIdx), y(trIdx), "Method", "classification", "NumPredictorsToSample", "all", "MinLeafSize", 5);
    [~, postF] = predict(m, x(teIdx));
    pIdx = find(strcmp(m.ClassNames, "1")); if isempty(pIdx), pIdx = 2; end
    scCv(teIdx) = postF(:, pIdx);
end
[rocCvAll{3,1}, rocCvAll{3,2}, ~, rocCvAll{3,3}] = perfcurve(y, scCv, true);

%% ROC on Weight_kg per Model

colors = [0.00 0.45 0.74; 0.85 0.33 0.10; 0.00 0.62 0.45];

% Training ROC
figure("Position", [100, 200, 1050, 360]);
tiledlayout(1, nModels, "TileSpacing", "compact", "Padding", "compact");

for m = 1:nModels
    nexttile;
    hold on; grid on;
    
    plot(rocTrAll{m, 1}, rocTrAll{m, 2}, "-", "Color", colors(m, :), "LineWidth", 2, ...
        "DisplayName", sprintf("AUC = %.3f", rocTrAll{m, 3}));
    plot([0 1], [0 1], "k:", "LineWidth", 1, "HandleVisibility", "off");
    
    xlabel("FPR");
    if m == 1
        ylabel("TPR");
    end
    title(modelNames(m), "FontWeight", "bold");
    legend("Location", "southeast");
    xlim([0 1]); ylim([0 1]);
    axis square;
    hold off;
end

sgtitle("Weight\_kg - ROC curves across models (Training Set)", "FontSize", 13, "FontWeight", "bold");

% 5-Fold Stratified CV ROC
figure("Position", [100, 600, 1050, 360]);
tiledlayout(1, nModels, "TileSpacing", "compact", "Padding", "compact");

for m = 1:nModels
    nexttile;
    hold on; grid on;
    
    plot(rocCvAll{m, 1}, rocCvAll{m, 2}, "-", "Color", colors(m, :), "LineWidth", 2, ...
        "DisplayName", sprintf("AUC = %.3f", rocCvAll{m, 3}));
    plot([0 1], [0 1], "k:", "LineWidth", 1, "HandleVisibility", "off");
    
    xlabel("FPR");
    if m == 1
        ylabel("TPR");
    end
    title(modelNames(m), "FontWeight", "bold");
    legend("Location", "southeast");
    xlim([0 1]); ylim([0 1]);
    axis square;
    hold off;
end

sgtitle(sprintf("Weight\\_kg - ROC curves across models (%d-Fold Stratified CV)", K), "FontSize", 13, "FontWeight", "bold");

%% overlapped ROC on Weight_kg (Logistic Regression, Linear SVC, Random Forest)

colors = [0.00 0.45 0.74; 0.85 0.33 0.10; 0.00 0.62 0.45];

% overlapped ROC 5-Fold Stratified CV
figure("Position", [150, 150, 750, 520]);
hold on; grid on;

for m = 1:nModels
    plot(rocCvAll{m, 1}, rocCvAll{m, 2}, "-", "Color", colors(m, :), "LineWidth", 2, ...
        "DisplayName", sprintf("%s (AUC = %.3f)", modelNames(m), rocCvAll{m, 3}));
end
plot([0 1], [0 1], "k--", "LineWidth", 1.2, "DisplayName", "Random classifier");

xlabel("False Positive Rate");
ylabel("True Positive Rate");
title(sprintf("Weight\\_kg - Overlapping ROC Curves (%d-Fold Stratified CV)", K), "FontWeight", "bold");
legend("Location", "southeast");
xlim([0 1]); ylim([0 1]);
axis square;
hold off;

% 2. overlapped ROC Training Set 
figure("Position", [200, 200, 750, 520]);
hold on; grid on;

for m = 1:nModels
    plot(rocTrAll{m, 1}, rocTrAll{m, 2}, "-", "Color", colors(m, :), "LineWidth", 2, ...
        "DisplayName", sprintf("%s (AUC = %.3f)", modelNames(m), rocTrAll{m, 3}));
end
plot([0 1], [0 1], "k--", "DisplayName", "Random classifier");

xlabel("False Positive Rate");
ylabel("True Positive Rate");
title("Weight\_kg - Overlapping ROC Curves (Training Set)", "FontWeight", "bold");
legend("Location", "southeast");
xlim([0 1]); ylim([0 1]);
axis square;
hold off;

%% One figure per model, each with 6 subplots (Train + CV ROC per feature)

featDisplay = strrep(featureNames, "_", " ");
baseFontSize = 14;
titleFontSize = 17;

modelNames = ["Logistic Regression", "Linear SVC", "Random Forest"];
nModels = numel(modelNames);
nFeat = numel(featureNames);

trainColors = [0.00 0.45 0.74;   % blue
               0.85 0.33 0.10;   % vermilion / orange-red
               0.00 0.62 0.45];  % bluish green

cvColors    = [0.35 0.71 0.91;   % sky blue
               0.93 0.69 0.13;   % warm amber / yellow
               0.65 0.34 0.65];  % purple

% Collect Train and CV ROC cells {FPR, TPR, AUC} from the single-feature sections above

rocTrSingle = cell(nModels, nFeat);
rocCvSingle = cell(nModels, nFeat);
for f = 1:nFeat
    rocTrSingle{1, f} = rocTrainLR(f, :);
    rocCvSingle{1, f} = rocCVLR(f, :);

    rocTrSingle{2, f} = rocTrainSVC(f, :);
    rocCvSingle{2, f} = rocCVSVC(f, :);

    rocTrSingle{3, f} = rocTrainRF(f, :);
    rocCvSingle{3, f} = rocCVRF(f, :);
end

for m = 1:nModels
    figure("Position", [100 + 30*(m-1), 100 + 30*(m-1), 1450, 820], "Color", "w");
    tM = tiledlayout(2, 3, "TileSpacing", "compact", "Padding", "compact");

    for f = 1:nFeat
        nexttile;
        hold on; grid on;

        fprTr = rocTrSingle{m, f}{1};
        tprTr = rocTrSingle{m, f}{2};
        aucTr = rocTrSingle{m, f}{3};

        fprCv = rocCvSingle{m, f}{1};
        tprCv = rocCvSingle{m, f}{2};
        aucCv = rocCvSingle{m, f}{3};

        plot(fprTr, tprTr, "-", "Color", trainColors(m, :), "LineWidth", 2.2, ...
            "DisplayName", sprintf("Train (AUC = %.3f)", aucTr));
        plot(fprCv, tprCv, "-", "Color", cvColors(m, :), "LineWidth", 2.2, ...
            "DisplayName", sprintf("CV (AUC = %.3f)", aucCv));
        plot([0 1], [0 1], "k:", "LineWidth", 1.1, "HandleVisibility", "off");

        xlabel("FPR", "FontSize", baseFontSize - 1, "FontWeight", "bold");
        ylabel("TPR", "FontSize", baseFontSize - 1, "FontWeight", "bold");
        title(featDisplay(f), "FontSize", baseFontSize + 1, "FontWeight", "bold", "Interpreter", "none");
        legend("Location", "southeast", "FontSize", baseFontSize - 3);
        xlim([0 1]); ylim([0 1]);
        axis square;
        set(gca, "FontSize", baseFontSize - 2);
        hold off;
    end

    title(tM, sprintf("%s - single-feature ROC curves (train vs %d-fold CV)", modelNames(m), K), ...
        "FontSize", titleFontSize, "FontWeight", "bold", "Interpreter", "none");
end

%% Single-feature decision boundaries on Weight_kg across models

rng(42);
baseFontSize = 14;
titleFontSize = 17;

x = data.Weight_kg;
sexCat = categorical(data.Sex);
groups = categories(sexCat);
idx = (1:numel(x))';

% Dense 1D grid along Weight_kg to find decision threshold
wGrid = linspace(min(x) - 5, max(x) + 5, 2000)';

% Logistic Regression (threshold at predicted probability = 0.5)
mdlLR = fitglm(x, y, "Distribution", "binomial", "Link", "logit");
pLR = predict(mdlLR, wGrid);
[~, iLR] = min(abs(pLR - 0.5));
threshLR = wGrid(iLR);

% Linear SVC (standardized; threshold at decision score = 0)
muSVC = mean(x);
sigSVC = std(x);
if sigSVC == 0, sigSVC = 1; end
mdlSVC = fitcsvm((x - muSVC) / sigSVC, y, ...
    "KernelFunction", "linear", "BoxConstraint", 1, "ClassNames", [false; true]);
[~, scSVC] = predict(mdlSVC, (wGrid - muSVC) / sigSVC);
[~, iSVC] = min(abs(scSVC(:, 2)));
threshSVC = wGrid(iSVC);

% Random Forest (threshold at posterior probability = 0.5)
rng(42);
mdlRF = TreeBagger(100, x, y, ...
    "Method", "classification", "NumPredictorsToSample", "all", "MinLeafSize", 5);
[~, postRF] = predict(mdlRF, wGrid);
posIdx = find(strcmp(mdlRF.ClassNames, "1"));
if isempty(posIdx), posIdx = 2; end
[~, iRF] = min(abs(postRF(:, posIdx) - 0.5));
threshRF = wGrid(iRF);

modelNames = {"Logistic Regression", "Linear SVC", "Random Forest"};
thresholds = [threshLR, threshSVC, threshRF];

figure("Position", [100, 100, 1550, 520], "Color", "w");
tW = tiledlayout(1, 3, "TileSpacing", "compact", "Padding", "compact");

ptColors = [0.85 0.25 0.45; 0.15 0.45 0.80];
yMin = wGrid(1);
yMax = wGrid(end);
xMin = 0.5;
xMax = numel(x) + 0.5;

for m = 1:3
    nexttile;
    hold on; grid on;
    
    th = thresholds(m);
    
    % Shaded regions below and above the weight threshold
    patch([xMin xMax xMax xMin], [yMin yMin th th], [1.0 0.93 0.95], ...
        "EdgeColor", "none", "HandleVisibility", "off");
    patch([xMin xMax xMax xMin], [th th yMax yMax], [0.92 0.96 1.0], ...
        "EdgeColor", "none", "HandleVisibility", "off");
    
    % Decision boundary line (weight threshold in kg)
    yline(th, "k-", "LineWidth", 2.4, ...
        "DisplayName", sprintf("Boundary (%.1f kg)", th));
    
    % Student weights colored by sex
    for g = 1:numel(groups)
        mask = (sexCat == groups{g});
        cIdx = mod(g - 1, size(ptColors, 1)) + 1;
        scatter(idx(mask), x(mask), 42, ptColors(cIdx, :), "filled", ...
            "MarkerEdgeColor", "k", "LineWidth", 0.5, ...
            "DisplayName", char(groups{g}));
    end

    xlim([xMin, xMax]);
    ylim([yMin, yMax]);
    xlabel("Student index", "FontSize", baseFontSize, "FontWeight", "bold");
    if m == 1
        ylabel("Weight (kg)", "FontSize", baseFontSize, "FontWeight", "bold");
    end
    title(modelNames{m}, "FontSize", baseFontSize + 2, "FontWeight", "bold", "Interpreter", "none");
    legend("Location", "northwest", "FontSize", baseFontSize - 2);
    set(gca, "FontSize", baseFontSize - 1);
    hold off;
end

title(tW, "Single-feature decision boundaries on weight", "FontSize", titleFontSize, "FontWeight", "bold");

%% Overfitting gap bar chart (AUC Train - AUC CV) across features and models

baseFontSize = 14;
titleFontSize = 17;

featDisplay = strrep(featureNames, "_", " ");
modelNames = ["Logistic Regression", "Linear SVC", "Random Forest"];
nModels = numel(modelNames);
nFeat = numel(featureNames);

aucTrMat = zeros(nFeat, nModels);
aucCvMat = zeros(nFeat, nModels);

for f = 1:nFeat
    aucTrMat(f, 1) = rocTrainLR{f, 3};
    aucCvMat(f, 1) = rocCVLR{f, 3};

    aucTrMat(f, 2) = rocTrainSVC{f, 3};
    aucCvMat(f, 2) = rocCVSVC{f, 3};

    aucTrMat(f, 3) = rocTrainRF{f, 3};
    aucCvMat(f, 3) = rocCVRF{f, 3};
end

gapMat = aucTrMat - aucCvMat;

modelColors = [0.00 0.45 0.74;   % blue - Logistic Regression
               0.85 0.33 0.10;   % vermilion - Linear SVC
               0.00 0.62 0.45];  % bluish green - Random Forest

figure("Position", [100, 100, 1300, 580], "Color", "w");
ax = axes;
hold(ax, "on"); grid(ax, "on");

b = bar(ax, gapMat, "grouped");
for m = 1:nModels
    b(m).FaceColor = modelColors(m, :);
    b(m).EdgeColor = "k";
    b(m).LineWidth = 0.6;
end

yline(ax, 0, "k-", "LineWidth", 1.2, "HandleVisibility", "off");

xticks(ax, 1:nFeat);
xticklabels(ax, featDisplay);
xtickangle(ax, 20);

ylabel(ax, "AUC gap (Train - CV)", "FontSize", baseFontSize, "FontWeight", "bold");
title(ax, sprintf("Overfitting gap across features (%d-fold stratified CV)", K), ...
    "FontSize", titleFontSize, "FontWeight", "bold");

yMin = min(0, min(gapMat(:))) - 0.015;
yMax = max(gapMat(:)) + 0.025;
ylim(ax, [yMin, yMax]);
set(ax, "FontSize", baseFontSize - 1);

lgd = legend(ax, b, modelNames, "Location", "northeast", "Interpreter", "none");
lgd.FontSize = baseFontSize - 1;
hold(ax, "off");