clc
clear
close all

%% Setup & data loading

rng(42);
baseFontSize = 14;
titleFontSize = 17;
set(groot, "defaultAxesFontSize", baseFontSize);
set(groot, "defaultTextFontSize", baseFontSize);

data = readtable("slt_student_classification.xlsx");
y = strcmp(string(data.Sex), "M");
K = 5;
cvp = cvpartition(y, "KFold", K, "Stratify", true);

pairFeatures = ["Height_cm", "Weight_kg"];
X2 = data{:, pairFeatures};
sexCat = categorical(data.Sex);
groups = categories(sexCat);

stdFit = @(M) deal(mean(M, 1), max(std(M, 0, 1), eps));

nGrid = 150;
gH = linspace(min(X2(:, 1)) - 3, max(X2(:, 1)) + 3, nGrid);
gW = linspace(min(X2(:, 2)) - 4, max(X2(:, 2)) + 4, nGrid);
[GH, GW] = meshgrid(gH, gW);
XGrid2 = [GH(:), GW(:)];
ptColors = [0.85 0.25 0.45; 0.15 0.45 0.80];

%% Scatter plot of height and weight

figure("Position", [100, 100, 950, 680], "Color", "w");
ax = axes;
hold(ax, "on"); grid(ax, "on");

hPts = gobjects(numel(groups), 1);
legPts = cell(1, numel(groups));
for g = 1:numel(groups)
    mask = (sexCat == groups{g});
    cIdx = mod(g - 1, size(ptColors, 1)) + 1;
    hPts(g) = scatter(ax, X2(mask, 1), X2(mask, 2), 75, ptColors(cIdx, :), "filled", ...
        "MarkerEdgeColor", "k", "LineWidth", 0.7);
    legPts{g} = char(groups{g});
end

xlabel(ax, "Height (cm)", "FontSize", baseFontSize + 1, "FontWeight", "bold");
ylabel(ax, "Weight (kg)", "FontSize", baseFontSize + 1, "FontWeight", "bold");
title(ax, "Height vs weight colored by sex", "FontSize", titleFontSize, "FontWeight", "bold");
xlim(ax, [min(X2(:, 1)) - 3, max(X2(:, 1)) + 3]);
ylim(ax, [min(X2(:, 2)) - 4, max(X2(:, 2)) + 4]);
set(ax, "FontSize", baseFontSize - 1);

lgd = legend(ax, hPts, legPts, "Location", "northwest");
lgd.FontSize = baseFontSize;
hold(ax, "off");

%% Logistic Regression

mdlLR2 = fitglm(X2, y, "Distribution", "binomial", "Link", "logit");
scoresTrainLR = predict(mdlLR2, X2);
[fprTrLR, tprTrLR, ~, aucTrLR] = perfcurve(y, scoresTrainLR, true);

scoresCVLR = zeros(numel(y), 1);
for k = 1:K
    trIdx = training(cvp, k);
    teIdx = test(cvp, k);

    mdlFoldLR = fitglm(X2(trIdx, :), y(trIdx), "Distribution", "binomial", "Link", "logit");
    scoresCVLR(teIdx) = predict(mdlFoldLR, X2(teIdx, :));
end
[fprCvLR, tprCvLR, ~, aucCvLR] = perfcurve(y, scoresCVLR, true);

fprintf("Logistic Regression (Height + Weight) -> AUC Train: %.3f | AUC CV: %.3f\n", aucTrLR, aucCvLR);

figure("Position", [100, 100, 1320, 540], "Color", "w");
tiledlayout(1, 2, "TileSpacing", "compact", "Padding", "compact");

ax = nexttile;
hold(ax, "on"); grid(ax, "on");
hTr = plot(ax, fprTrLR, tprTrLR, "-", "Color", [0.00 0.45 0.74], "LineWidth", 2.4);
hCv = plot(ax, fprCvLR, tprCvLR, "-", "Color", [0.35 0.71 0.91], "LineWidth", 2.4);
plot(ax, [0 1], [0 1], "k:", "LineWidth", 1.2, "HandleVisibility", "off");

xlabel(ax, "False positive rate", "FontSize", baseFontSize, "FontWeight", "bold");
ylabel(ax, "True positive rate", "FontSize", baseFontSize, "FontWeight", "bold");
title(ax, "Logistic Regression ROC curve", "FontSize", baseFontSize + 2, "FontWeight", "bold");
xlim(ax, [0 1]); ylim(ax, [0 1]);
axis(ax, "square");
set(ax, "FontSize", baseFontSize - 1);
lgd = legend(ax, [hTr, hCv], { ...
    sprintf("Train (AUC = %.3f)", aucTrLR), ...
    sprintf("CV (AUC = %.3f)", aucCvLR)}, "Location", "southeast");
lgd.FontSize = baseFontSize - 1;
hold(ax, "off");

ax = nexttile;
hold(ax, "on"); grid(ax, "on");
Z_LR = reshape(predict(mdlLR2, XGrid2), size(GH));
regionMask = double(Z_LR >= 0.5);

contourf(ax, GH, GW, regionMask, [0 0.5 1], "LineStyle", "none");
colormap(ax, [1.0 0.92 0.95; 0.92 0.95 1.0]);
[~, hDb] = contour(ax, GH, GW, Z_LR, [0.5 0.5], "k-", "LineWidth", 2.4);

hPts = gobjects(numel(groups), 1);
legPts = cell(1, numel(groups));
for g = 1:numel(groups)
    mask = (sexCat == groups{g});
    cIdx = mod(g - 1, size(ptColors, 1)) + 1;
    hPts(g) = scatter(ax, X2(mask, 1), X2(mask, 2), 48, ptColors(cIdx, :), "filled", ...
        "MarkerEdgeColor", "k", "LineWidth", 0.6);
    legPts{g} = char(groups{g});
end

xlabel(ax, "Height (cm)", "FontSize", baseFontSize, "FontWeight", "bold");
ylabel(ax, "Weight (kg)", "FontSize", baseFontSize, "FontWeight", "bold");
title(ax, "Logistic Regression decision boundary", "FontSize", baseFontSize + 2, "FontWeight", "bold");
xlim(ax, [gH(1), gH(end)]);
ylim(ax, [gW(1), gW(end)]);
set(ax, "FontSize", baseFontSize - 1);
lgd = legend(ax, [hDb; hPts], [{"Decision boundary"}, legPts], "Location", "northwest");
lgd.FontSize = baseFontSize - 1;
hold(ax, "off");

%% Linear SVC

[muFullSVC, sigFullSVC] = stdFit(X2);
X2TrainStd = (X2 - muFullSVC) ./ sigFullSVC;

mdlSVC2 = fitcsvm(X2TrainStd, y, ...
    "KernelFunction", "linear", ...
    "BoxConstraint", 1, ...
    "ClassNames", [false; true]);
[~, scoresTrainSVC] = predict(mdlSVC2, X2TrainStd);
[fprTrSVC, tprTrSVC, ~, aucTrSVC] = perfcurve(y, scoresTrainSVC(:, 2), true);

scoresCVSVC = zeros(numel(y), 1);
for k = 1:K
    trIdx = training(cvp, k);
    teIdx = test(cvp, k);

    [muFold, sigFold] = stdFit(X2(trIdx, :));
    xTrStd = (X2(trIdx, :) - muFold) ./ sigFold;
    xTeStd = (X2(teIdx, :) - muFold) ./ sigFold;

    mdlFoldSVC = fitcsvm(xTrStd, y(trIdx), ...
        "KernelFunction", "linear", ...
        "BoxConstraint", 1, ...
        "ClassNames", [false; true]);
    [~, scFold] = predict(mdlFoldSVC, xTeStd);
    scoresCVSVC(teIdx) = scFold(:, 2);
end
[fprCvSVC, tprCvSVC, ~, aucCvSVC] = perfcurve(y, scoresCVSVC, true);

fprintf("Linear SVC (Height + Weight) -> AUC Train: %.3f | AUC CV: %.3f\n", aucTrSVC, aucCvSVC);

figure("Position", [120, 120, 1320, 540], "Color", "w");
tiledlayout(1, 2, "TileSpacing", "compact", "Padding", "compact");

ax = nexttile;
hold(ax, "on"); grid(ax, "on");
hTr = plot(ax, fprTrSVC, tprTrSVC, "-", "Color", [0.85 0.33 0.10], "LineWidth", 2.4);
hCv = plot(ax, fprCvSVC, tprCvSVC, "-", "Color", [0.93 0.69 0.13], "LineWidth", 2.4);
plot(ax, [0 1], [0 1], "k:", "LineWidth", 1.2, "HandleVisibility", "off");

xlabel(ax, "False positive rate", "FontSize", baseFontSize, "FontWeight", "bold");
ylabel(ax, "True positive rate", "FontSize", baseFontSize, "FontWeight", "bold");
title(ax, "Linear SVC ROC curve", "FontSize", baseFontSize + 2, "FontWeight", "bold");
xlim(ax, [0 1]); ylim(ax, [0 1]);
axis(ax, "square");
set(ax, "FontSize", baseFontSize - 1);
lgd = legend(ax, [hTr, hCv], { ...
    sprintf("Train (AUC = %.3f)", aucTrSVC), ...
    sprintf("CV (AUC = %.3f)", aucCvSVC)}, "Location", "southeast");
lgd.FontSize = baseFontSize - 1;
hold(ax, "off");

ax = nexttile;
hold(ax, "on"); grid(ax, "on");
[~, scGridSVC] = predict(mdlSVC2, (XGrid2 - muFullSVC) ./ sigFullSVC);
Z_SVC = reshape(scGridSVC(:, 2), size(GH));
regionMask = double(Z_SVC >= 0);

contourf(ax, GH, GW, regionMask, [0 0.5 1], "LineStyle", "none");
colormap(ax, [1.0 0.92 0.95; 0.92 0.95 1.0]);
[~, hDb] = contour(ax, GH, GW, Z_SVC, [0 0], "k-", "LineWidth", 2.4);

hPts = gobjects(numel(groups), 1);
legPts = cell(1, numel(groups));
for g = 1:numel(groups)
    mask = (sexCat == groups{g});
    cIdx = mod(g - 1, size(ptColors, 1)) + 1;
    hPts(g) = scatter(ax, X2(mask, 1), X2(mask, 2), 48, ptColors(cIdx, :), "filled", ...
        "MarkerEdgeColor", "k", "LineWidth", 0.6);
    legPts{g} = char(groups{g});
end

xlabel(ax, "Height (cm)", "FontSize", baseFontSize, "FontWeight", "bold");
ylabel(ax, "Weight (kg)", "FontSize", baseFontSize, "FontWeight", "bold");
title(ax, "Linear SVC decision boundary", "FontSize", baseFontSize + 2, "FontWeight", "bold");
xlim(ax, [gH(1), gH(end)]);
ylim(ax, [gW(1), gW(end)]);
set(ax, "FontSize", baseFontSize - 1);
lgd = legend(ax, [hDb; hPts], [{"Decision boundary"}, legPts], "Location", "northwest");
lgd.FontSize = baseFontSize - 1;
hold(ax, "off");

%% Random Forest

nTreesRF = 100;

rng(42);
mdlRF2 = TreeBagger(nTreesRF, X2, y, ...
    "Method", "classification", ...
    "NumPredictorsToSample", 1, ...
    "MinLeafSize", 5);
[~, postTrainRF] = predict(mdlRF2, X2);
posIdxFull = find(strcmp(mdlRF2.ClassNames, "1"));
if isempty(posIdxFull), posIdxFull = 2; end
scoresTrainRF = postTrainRF(:, posIdxFull);
[fprTrRF, tprTrRF, ~, aucTrRF] = perfcurve(y, scoresTrainRF, true);

scoresCVRF = zeros(numel(y), 1);
for k = 1:K
    trIdx = training(cvp, k);
    teIdx = test(cvp, k);

    rng(42);
    mdlFoldRF = TreeBagger(nTreesRF, X2(trIdx, :), y(trIdx), ...
        "Method", "classification", ...
        "NumPredictorsToSample", 1, ...
        "MinLeafSize", 5);
    [~, postFold] = predict(mdlFoldRF, X2(teIdx, :));
    posIdxFold = find(strcmp(mdlFoldRF.ClassNames, "1"));
    if isempty(posIdxFold), posIdxFold = 2; end
    scoresCVRF(teIdx) = postFold(:, posIdxFold);
end
[fprCvRF, tprCvRF, ~, aucCvRF] = perfcurve(y, scoresCVRF, true);

fprintf("Random Forest (Height + Weight) -> AUC Train: %.3f | AUC CV: %.3f\n", aucTrRF, aucCvRF);

figure("Position", [140, 140, 1320, 540], "Color", "w");
tiledlayout(1, 2, "TileSpacing", "compact", "Padding", "compact");

ax = nexttile;
hold(ax, "on"); grid(ax, "on");
hTr = plot(ax, fprTrRF, tprTrRF, "-", "Color", [0.00 0.62 0.45], "LineWidth", 2.4);
hCv = plot(ax, fprCvRF, tprCvRF, "-", "Color", [0.65 0.34 0.65], "LineWidth", 2.4);
plot(ax, [0 1], [0 1], "k:", "LineWidth", 1.2, "HandleVisibility", "off");

xlabel(ax, "False positive rate", "FontSize", baseFontSize, "FontWeight", "bold");
ylabel(ax, "True positive rate", "FontSize", baseFontSize, "FontWeight", "bold");
title(ax, "Random Forest ROC curve", "FontSize", baseFontSize + 2, "FontWeight", "bold");
xlim(ax, [0 1]); ylim(ax, [0 1]);
axis(ax, "square");
set(ax, "FontSize", baseFontSize - 1);
lgd = legend(ax, [hTr, hCv], { ...
    sprintf("Train (AUC = %.3f)", aucTrRF), ...
    sprintf("CV (AUC = %.3f)", aucCvRF)}, "Location", "southeast");
lgd.FontSize = baseFontSize - 1;
hold(ax, "off");

ax = nexttile;
hold(ax, "on"); grid(ax, "on");
[~, postGridRF] = predict(mdlRF2, XGrid2);
Z_RF = reshape(postGridRF(:, posIdxFull), size(GH));
regionMask = double(Z_RF >= 0.5);

contourf(ax, GH, GW, regionMask, [0 0.5 1], "LineStyle", "none");
colormap(ax, [1.0 0.92 0.95; 0.92 0.95 1.0]);
[~, hDb] = contour(ax, GH, GW, Z_RF, [0.5 0.5], "k-", "LineWidth", 2.4);

hPts = gobjects(numel(groups), 1);
legPts = cell(1, numel(groups));
for g = 1:numel(groups)
    mask = (sexCat == groups{g});
    cIdx = mod(g - 1, size(ptColors, 1)) + 1;
    hPts(g) = scatter(ax, X2(mask, 1), X2(mask, 2), 48, ptColors(cIdx, :), "filled", ...
        "MarkerEdgeColor", "k", "LineWidth", 0.6);
    legPts{g} = char(groups{g});
end

xlabel(ax, "Height (cm)", "FontSize", baseFontSize, "FontWeight", "bold");
ylabel(ax, "Weight (kg)", "FontSize", baseFontSize, "FontWeight", "bold");
title(ax, "Random Forest decision boundary", "FontSize", baseFontSize + 2, "FontWeight", "bold");
xlim(ax, [gH(1), gH(end)]);
ylim(ax, [gW(1), gW(end)]);
set(ax, "FontSize", baseFontSize - 1);
lgd = legend(ax, [hDb; hPts], [{"Decision boundary"}, legPts], "Location", "northwest");
lgd.FontSize = baseFontSize - 1;
hold(ax, "off");

%% Train and CV ROC comparison: 3 subplots per figure (one per model)

modelNames = ["Logistic Regression", "Linear SVC", "Random Forest"];
nModels = numel(modelNames);

rocTrAll2D = {
    fprTrLR,  tprTrLR,  aucTrLR;
    fprTrSVC, tprTrSVC, aucTrSVC;
    fprTrRF,  tprTrRF,  aucTrRF
};

rocCvAll2D = {
    fprCvLR,  tprCvLR,  aucCvLR;
    fprCvSVC, tprCvSVC, aucCvSVC;
    fprCvRF,  tprCvRF,  aucCvRF
};

modelColors = [0.00 0.45 0.74;
               0.85 0.33 0.10;
               0.00 0.62 0.45];

figure("Position", [100, 100, 1550, 500], "Color", "w");
tTrain3 = tiledlayout(1, nModels, "TileSpacing", "compact", "Padding", "compact");
for m = 1:nModels
    ax = nexttile;
    hold(ax, "on"); grid(ax, "on");

    hLine = plot(ax, rocTrAll2D{m, 1}, rocTrAll2D{m, 2}, "-", ...
        "Color", modelColors(m, :), "LineWidth", 2.4);
    plot(ax, [0 1], [0 1], "k:", "LineWidth", 1.2, "HandleVisibility", "off");

    xlabel(ax, "FPR", "FontSize", baseFontSize, "FontWeight", "bold");
    if m == 1
        ylabel(ax, "TPR", "FontSize", baseFontSize, "FontWeight", "bold");
    end
    title(ax, modelNames(m), "FontSize", baseFontSize + 2, "FontWeight", "bold", "Interpreter", "none");

    xlim(ax, [0 1]); ylim(ax, [0 1]);
    axis(ax, "square");
    set(ax, "FontSize", baseFontSize - 1);

    lgd = legend(ax, hLine, {sprintf("Train (AUC = %.3f)", rocTrAll2D{m, 3})}, ...
        "Location", "southeast");
    lgd.FontSize = baseFontSize - 1;
    hold(ax, "off");
end
title(tTrain3, "Height and weight training ROC curves across models", ...
    "FontSize", titleFontSize, "FontWeight", "bold");

figure("Position", [140, 140, 1550, 500], "Color", "w");
tCv3 = tiledlayout(1, nModels, "TileSpacing", "compact", "Padding", "compact");
for m = 1:nModels
    ax = nexttile;
    hold(ax, "on"); grid(ax, "on");

    hLine = plot(ax, rocCvAll2D{m, 1}, rocCvAll2D{m, 2}, "-", ...
        "Color", modelColors(m, :), "LineWidth", 2.4);
    plot(ax, [0 1], [0 1], "k:", "LineWidth", 1.2, "HandleVisibility", "off");

    xlabel(ax, "FPR", "FontSize", baseFontSize, "FontWeight", "bold");
    if m == 1
        ylabel(ax, "TPR", "FontSize", baseFontSize, "FontWeight", "bold");
    end
    title(ax, modelNames(m), "FontSize", baseFontSize + 2, "FontWeight", "bold", "Interpreter", "none");

    xlim(ax, [0 1]); ylim(ax, [0 1]);
    axis(ax, "square");
    set(ax, "FontSize", baseFontSize - 1);

    lgd = legend(ax, hLine, {sprintf("CV (AUC = %.3f)", rocCvAll2D{m, 3})}, ...
        "Location", "southeast");
    lgd.FontSize = baseFontSize - 1;
    hold(ax, "off");
end
title(tCv3, sprintf("Height and weight %d-fold CV ROC curves across models", K), ...
    "FontSize", titleFontSize, "FontWeight", "bold");

%% Summary 3-panel 2D decision boundary subplot across models

Z_LR2  = reshape(predict(mdlLR2, XGrid2), size(GH));
[~, scG_SVC] = predict(mdlSVC2, (XGrid2 - muFullSVC) ./ sigFullSVC);
Z_SVC2 = reshape(scG_SVC(:, 2), size(GH));
[~, postG_RF] = predict(mdlRF2, XGrid2);
Z_RF2  = reshape(postG_RF(:, posIdxFull), size(GH));

grids2  = {Z_LR2, Z_SVC2, Z_RF2};
levels2 = {0.5, 0, 0.5};

figure("Position", [100, 100, 1550, 520], "Color", "w");
tAllDb = tiledlayout(1, nModels, "TileSpacing", "compact", "Padding", "compact");
for m = 1:nModels
    ax = nexttile;
    hold(ax, "on"); grid(ax, "on");

    Z = grids2{m};
    lvl = levels2{m};

    regionMask = double(Z >= lvl);
    contourf(ax, GH, GW, regionMask, [0 0.5 1], "LineStyle", "none");
    colormap(ax, [1.0 0.92 0.95; 0.92 0.95 1.0]);

    [~, hDb] = contour(ax, GH, GW, Z, [lvl lvl], "k-", "LineWidth", 2.4);

    hPts = gobjects(numel(groups), 1);
    legPts = cell(1, numel(groups));
    for g = 1:numel(groups)
        mask = (sexCat == groups{g});
        cIdx = mod(g - 1, size(ptColors, 1)) + 1;
        hPts(g) = scatter(ax, X2(mask, 1), X2(mask, 2), 48, ptColors(cIdx, :), "filled", ...
            "MarkerEdgeColor", "k", "LineWidth", 0.6);
        legPts{g} = char(groups{g});
    end

    xlabel(ax, "Height (cm)", "FontSize", baseFontSize, "FontWeight", "bold");
    if m == 1
        ylabel(ax, "Weight (kg)", "FontSize", baseFontSize, "FontWeight", "bold");
    end
    title(ax, modelNames(m), "FontSize", baseFontSize + 2, "FontWeight", "bold", "Interpreter", "none");

    xlim(ax, [gH(1), gH(end)]);
    ylim(ax, [gW(1), gW(end)]);
    set(ax, "FontSize", baseFontSize - 1);

    lgd = legend(ax, [hDb; hPts], [{"Decision boundary"}, legPts], "Location", "northwest");
    lgd.FontSize = baseFontSize - 1;
    hold(ax, "off");
end
title(tAllDb, "Decision boundaries using height and weight across models", ...
    "FontSize", titleFontSize, "FontWeight", "bold");

%% Confusion matrices (5-fold stratified CV)

nSamples = numel(y);
predLR_CV  = false(nSamples, 1);
predSVC_CV = false(nSamples, 1);
predRF_CV  = false(nSamples, 1);

for k = 1:K
    trIdx = training(cvp, k);
    teIdx = test(cvp, k);

    XTr = X2(trIdx, :);
    yTr = y(trIdx);
    XTe = X2(teIdx, :);

    mdlLR = fitglm(XTr, yTr, "Distribution", "binomial", "Link", "logit");
    predLR_CV(teIdx) = (predict(mdlLR, XTe) >= 0.5);

    [muFold, sigFold] = stdFit(XTr);
    mdlSVC = fitcsvm((XTr - muFold) ./ sigFold, yTr, ...
        "KernelFunction", "linear", "BoxConstraint", 1, "ClassNames", [false; true]);
    predSVC_CV(teIdx) = predict(mdlSVC, (XTe - muFold) ./ sigFold);

    rng(42);
    mdlRF = TreeBagger(100, XTr, yTr, ...
        "Method", "classification", "NumPredictorsToSample", 1, "MinLeafSize", 5);
    [~, postRF] = predict(mdlRF, XTe);
    posIdx = find(strcmp(mdlRF.ClassNames, "1"));
    if isempty(posIdx), posIdx = 2; end
    predRF_CV(teIdx) = (postRF(:, posIdx) >= 0.5);
end

trueCat = categorical(y, [false, true], ["F", "M"]);
predsCat = { ...
    categorical(predLR_CV,  [false, true], ["F", "M"]), ...
    categorical(predSVC_CV, [false, true], ["F", "M"]), ...
    categorical(predRF_CV,  [false, true], ["F", "M"]) ...
};

figure("Position", [100, 100, 1550, 500], "Color", "w");
tCM = tiledlayout(1, 3, "TileSpacing", "compact", "Padding", "compact");
for m = 1:3
    nexttile;
    cm = confusionchart(trueCat, predsCat{m}, ...
        "RowSummary", "row-normalized", ...
        "ColumnSummary", "column-normalized");
    acc = mean(predsCat{m} == trueCat) * 100;
    cm.Title = sprintf("%s (Acc = %.1f%%)", modelNames(m), acc);
    cm.FontSize = baseFontSize - 1;
    cm.DiagonalColor = [0.15 0.45 0.80];
    cm.OffDiagonalColor = [0.85 0.25 0.45];
end
title(tCM, sprintf("Confusion matrices on Height & Weight (%d-fold stratified CV)", K), ...
    "FontSize", titleFontSize, "FontWeight", "bold");

%% ROC comparison (5-fold stratified CV): Weight_kg (1D) vs Height_cm + Weight_kg (2D)

X1 = data.Weight_kg;

roc1D = cell(nModels, 3);
roc2D = cell(nModels, 3);

sc1_LR = zeros(nSamples, 1);  sc2_LR = zeros(nSamples, 1);
sc1_SV = zeros(nSamples, 1);  sc2_SV = zeros(nSamples, 1);
sc1_RF = zeros(nSamples, 1);  sc2_RF = zeros(nSamples, 1);

for k = 1:K
    trIdx = training(cvp, k);
    teIdx = test(cvp, k);
    yTr = y(trIdx);

    x1Tr = X1(trIdx); x1Te = X1(teIdx);
    mLR1 = fitglm(x1Tr, yTr, "Distribution", "binomial", "Link", "logit");
    sc1_LR(teIdx) = predict(mLR1, x1Te);

    [mu1, sig1] = stdFit(x1Tr);
    mSV1 = fitcsvm((x1Tr - mu1) ./ sig1, yTr, ...
        "KernelFunction", "linear", "BoxConstraint", 1, "ClassNames", [false; true]);
    [~, s1] = predict(mSV1, (x1Te - mu1) ./ sig1);
    sc1_SV(teIdx) = s1(:, 2);

    rng(42);
    mRF1 = TreeBagger(100, x1Tr, yTr, ...
        "Method", "classification", "NumPredictorsToSample", "all", "MinLeafSize", 5);
    [~, p1] = predict(mRF1, x1Te);
    idx1 = find(strcmp(mRF1.ClassNames, "1"));
    if isempty(idx1), idx1 = 2; end
    sc1_RF(teIdx) = p1(:, idx1);

    x2Tr = X2(trIdx, :); x2Te = X2(teIdx, :);
    mLR2 = fitglm(x2Tr, yTr, "Distribution", "binomial", "Link", "logit");
    sc2_LR(teIdx) = predict(mLR2, x2Te);

    [mu2, sig2] = stdFit(x2Tr);
    mSV2 = fitcsvm((x2Tr - mu2) ./ sig2, yTr, ...
        "KernelFunction", "linear", "BoxConstraint", 1, "ClassNames", [false; true]);
    [~, s2] = predict(mSV2, (x2Te - mu2) ./ sig2);
    sc2_SV(teIdx) = s2(:, 2);

    rng(42);
    mRF2 = TreeBagger(100, x2Tr, yTr, ...
        "Method", "classification", "NumPredictorsToSample", 1, "MinLeafSize", 5);
    [~, p2] = predict(mRF2, x2Te);
    idx2 = find(strcmp(mRF2.ClassNames, "1"));
    if isempty(idx2), idx2 = 2; end
    sc2_RF(teIdx) = p2(:, idx2);
end

[roc1D{1,1}, roc1D{1,2}, ~, roc1D{1,3}] = perfcurve(y, sc1_LR, true);
[roc2D{1,1}, roc2D{1,2}, ~, roc2D{1,3}] = perfcurve(y, sc2_LR, true);

[roc1D{2,1}, roc1D{2,2}, ~, roc1D{2,3}] = perfcurve(y, sc1_SV, true);
[roc2D{2,1}, roc2D{2,2}, ~, roc2D{2,3}] = perfcurve(y, sc2_SV, true);

[roc1D{3,1}, roc1D{3,2}, ~, roc1D{3,3}] = perfcurve(y, sc1_RF, true);
[roc2D{3,1}, roc2D{3,2}, ~, roc2D{3,3}] = perfcurve(y, sc2_RF, true);

col1D = [0.85 0.33 0.10];
col2D = [0.00 0.45 0.74];

figure("Position", [100, 100, 1550, 520], "Color", "w");
tCmp = tiledlayout(1, 3, "TileSpacing", "compact", "Padding", "compact");
for m = 1:nModels
    ax = nexttile;
    hold(ax, "on"); grid(ax, "on");

    h1 = plot(ax, roc1D{m,1}, roc1D{m,2}, "-", "Color", col1D, "LineWidth", 2.2);
    h2 = plot(ax, roc2D{m,1}, roc2D{m,2}, "-", "Color", col2D, "LineWidth", 2.4);
    plot(ax, [0 1], [0 1], "k:", "LineWidth", 1.1, "HandleVisibility", "off");

    xlabel(ax, "FPR", "FontSize", baseFontSize, "FontWeight", "bold");
    if m == 1
        ylabel(ax, "TPR", "FontSize", baseFontSize, "FontWeight", "bold");
    end
    title(ax, modelNames(m), "FontSize", baseFontSize + 2, "FontWeight", "bold", "Interpreter", "none");

    xlim(ax, [0 1]); ylim(ax, [0 1]);
    axis(ax, "square");
    set(ax, "FontSize", baseFontSize - 1);

    lgd = legend(ax, [h1, h2], { ...
        sprintf("Weight only (AUC = %.3f)", roc1D{m,3}), ...
        sprintf("Height + Weight (AUC = %.3f)", roc2D{m,3})}, ...
        "Location", "southeast");
    lgd.FontSize = baseFontSize - 2;
    hold(ax, "off");
end
title(tCmp, sprintf("ROC comparison: Weight vs Height + Weight (%d-fold stratified CV)", K), ...
    "FontSize", titleFontSize, "FontWeight", "bold");