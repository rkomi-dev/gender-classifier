clc
close all
clear

%% Data loading

data = readtable("slt_student_classification.xlsx");

featureNames = ["Height_cm", "Weight_kg", ...
                "Analysis_1A", "Analysis_2B", ...
                "Geometry_Algebra", "Physics_1A"];
displayNames = strrep(featureNames, "_", " ");

X = data{:, featureNames};
X2 = data{:, ["Height_cm", "Weight_kg"]};
sexCat = categorical(data.Sex);
groups = categories(sexCat);

% Presentation typography settings
baseFontSize = 14;
titleFontSize = 17;
set(groot, "defaultAxesFontSize", baseFontSize);
set(groot, "defaultTextFontSize", baseFontSize);

%% Height vs weight by sex

figure("Position", [100, 100, 950, 680], "Color", "w");
ax = axes;
hold(ax, "on"); grid(ax, "on");

ptColors = [0.85 0.25 0.45; 0.15 0.45 0.80];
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

%% Scatter plot matrix (F vs M)

fig2 = figure("Position", [100, 100, 1500, 1080], "Color", "w");
n = numel(featureNames);
t2 = tiledlayout(n, n, "TileSpacing", "compact", "Padding", "compact");

isF = (sexCat == "F");
isM = (sexCat == "M");

colorF = [0.80 0.22 0.45]; 
colorM = [0.00 0.45 0.74]; 

hF = gobjects(1);
hM = gobjects(1);

for r = 1:n
    for c = 1:n
        ax = nexttile;
        if r == c
            axis(ax, "off");
            text(ax, 0.5, 0.5, displayNames(c), ...
                "Units", "normalized", ...
                "HorizontalAlignment", "center", ...
                "VerticalAlignment", "middle", ...
                "FontSize", 13, ...
                "FontWeight", "bold", ...
                "Interpreter", "none");
        else
            hold(ax, "on");
            hF = scatter(ax, X(isF, c), X(isF, r), 20, colorF, "filled", ...
                "MarkerFaceAlpha", 0.75, "DisplayName", "F");
            hM = scatter(ax, X(isM, c), X(isM, r), 20, colorM, "filled", ...
                "MarkerFaceAlpha", 0.75, "DisplayName", "M");
            grid(ax, "on");
            box(ax, "on");
            set(ax, "FontSize", 10);
            hold(ax, "off");
        end
    end
end

lgd = legend([hF, hM], "Orientation", "horizontal", "Location", "southoutside");
lgd.Layout.Tile = "south";
lgd.FontSize = 12;

title(t2, "Scatter matrix of all features by sex", ...
    "FontSize", titleFontSize, "FontWeight", "bold");

%% Correlation heatmap

R = corr(X);
fig3 = figure("Position", [100, 100, 980, 760], "Color", "w");
h = heatmap(displayNames, displayNames, round(R, 2));
h.Title = "Feature correlation matrix";
h.FontSize = 13;

%% Classes distribution

fig4 = figure("Position", [100, 100, 820, 620], "Color", "w");
b = bar(countcats(sexCat), "BarWidth", 0.55);
grid on;

text(b.XEndPoints, b.YEndPoints, string(b.YData), ...
    "HorizontalAlignment", "center", "VerticalAlignment", "bottom", ...
    "FontSize", baseFontSize + 1, "FontWeight", "bold");
ylim([0, max(b.YData) * 1.1]);   % spazio per il numero sopra la barra

xticklabels(categories(sexCat));
xlabel("Sex", "FontSize", baseFontSize + 1, "FontWeight", "bold");
ylabel("Number of students", "FontSize", baseFontSize + 1, "FontWeight", "bold");
title("Classes distribution in the dataset", "FontSize", titleFontSize, "FontWeight", "bold");

%% Marginal distributions

fig5 = figure("Position", [100, 100, 1400, 820], "Color", "w");
t5 = tiledlayout(2, 3, "TileSpacing", "compact", "Padding", "compact");
for i = 1:numel(featureNames)
    nexttile;
    histogram(data.(featureNames(i)));
    title(displayNames(i), "FontSize", baseFontSize + 1, "FontWeight", "bold", "Interpreter", "none");
    ylabel("Count", "FontSize", baseFontSize);
    grid on;
end
title(t5, "Marginal distributions of features", "FontSize", titleFontSize, "FontWeight", "bold");

%% Boxplots by sex

fig6 = figure("Position", [100, 100, 1400, 820], "Color", "w");
t6 = tiledlayout(2, 3, "TileSpacing", "compact", "Padding", "compact");
for i = 1:numel(featureNames)
    nexttile;
    boxchart(sexCat, data.(featureNames(i)));
    title(displayNames(i), "FontSize", baseFontSize + 1, "FontWeight", "bold", "Interpreter", "none");
    xlabel("Sex", "FontSize", baseFontSize);
    grid on;
end
title(t6, "Feature distributions by sex", "FontSize", titleFontSize, "FontWeight", "bold");

%% 6-panel single-feature scatter plots colored by Sex

allVars = string(data.Properties.VariableNames);
isNum = varfun(@isnumeric, data, "OutputFormat", "uniform");
numVars = allVars(isNum);
excludeVars = ["Sex", "y", "Target", "ID", "Id", "StudentID"];
featVars = numVars(~ismember(numVars, excludeVars));

priorityCols = ["Height_cm", "Weight_kg"];
firstCols = priorityCols(ismember(priorityCols, featVars));
otherCols = featVars(~ismember(featVars, firstCols));
orderedCols = [firstCols, otherCols];

nPanels = min(6, numel(orderedCols));
selectedCols = orderedCols(1:nPanels);

idxAll = (1:height(data))';

figure("Position", [100, 100, 1550, 820], "Color", "w");
tSixFeat = tiledlayout(2, 3, "TileSpacing", "compact", "Padding", "compact");

for p = 1:nPanels
    ax = nexttile;
    hold(ax, "on"); grid(ax, "on");

    colName = selectedCols(p);
    vals = data.(colName);
    prettyLabel = strrep(char(colName), "_", " ");
    prettyLabel(1) = upper(prettyLabel(1));

    hPts = gobjects(numel(groups), 1);
    legPts = cell(1, numel(groups));
    for g = 1:numel(groups)
        mask = (sexCat == groups{g});
        cIdx = mod(g - 1, size(ptColors, 1)) + 1;
        hPts(g) = scatter(ax, idxAll(mask), vals(mask), 55, ptColors(cIdx, :), "filled", ...
            "MarkerEdgeColor", "k", "LineWidth", 0.6);
        legPts{g} = char(groups{g});
    end

    if mod(p - 1, 3) == 0
        xlabel(ax, "Sample index", "FontSize", baseFontSize, "FontWeight", "bold");
    end
    ylabel(ax, prettyLabel, "FontSize", baseFontSize, "FontWeight", "bold");
    title(ax, sprintf("%s by sex", lower(prettyLabel)), ...
        "FontSize", baseFontSize + 1, "FontWeight", "bold", "Interpreter", "none");

    padY = max(range(vals) * 0.08, eps);
    xlim(ax, [1, numel(idxAll)]);
    ylim(ax, [min(vals) - padY, max(vals) + padY]);
    set(ax, "FontSize", baseFontSize - 1);

    if p == 1
        lgd = legend(ax, hPts, legPts, "Location", "best");
        lgd.FontSize = baseFontSize - 1;
    end

    hold(ax, "off");
end

title(tSixFeat, "Single-feature scatter distributions by sex", ...
    "FontSize", titleFontSize, "FontWeight", "bold");

%% mean and standard deviation by sex

y = strcmp(string(data.Sex), "M");
Stats = table(featureNames(:), ...
    mean(X(~y, :))', std(X(~y, :))', ...
    mean(X(y, :))',  std(X(y, :))', ...
    'VariableNames', {'Feature', 'Mean_F', 'Std_F', 'Mean_M', 'Std_M'});
disp(Stats);