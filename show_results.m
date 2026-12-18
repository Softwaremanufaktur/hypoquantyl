function show_results
%% show_results: one-click plot of velocity and REGR from a tracking result
% Open this file in MATLAB and press the green Run button.
%
% It asks for a tracking result file, which HypoQuantyl saves as
%   <odir>/output/<date>/tracking/<date>_tracking_<experiment>_<N>genotypes.mat
% and shows the mean velocity (left) and mean REGR (right) along the hypocotyl
% over time, the same plot as the Analysis section of
% tests/hypoquantyl_testing_script.m. The plot is also saved as a PNG image
% next to the .mat file.
%
% The folder picked is remembered for the next run. The MATLAB search path is
% put back as it was when this finishes, so HypoQuantyl's functions cannot get
% in the way of other projects.

% Put the search path back as it was when this function ends, however it ends
oldpath = path;
rst     = onCleanup(@() path(oldpath)); %#ok<NASGU>
ttl     = 'Show results';

try
    %% Add HypoQuantyl to the MATLAB path [without the .git folder]
    hqdir = fileparts(mfilename('fullpath'));
    if isempty(hqdir); hqdir = pwd; end
    hqpth = strsplit(genpath(hqdir), pathsep);
    hqpth = hqpth(~cellfun(@isempty, hqpth) & ...
        ~contains(hqpth, [filesep '.git']));
    addpath(strjoin(hqpth, pathsep));

    %% Pick the tracking result [start where we were last time]
    f0 = getpref('HypoQuantyl', 'resultsFile', hqdir);
    [fnm , fpt] = uigetfile({'*.mat', 'MAT-files (*.mat)'}, ...
        'Choose a tracking result (..._tracking_....mat)', f0);
    if isequal(fnm, 0); fprintf('No file chosen.\n'); return; end
    fin = fullfile(fpt, fnm);
    setpref('HypoQuantyl', 'resultsFile', fin);

    % Check the file holds tracking results before loading it
    info = whos('-file', fin);
    vars = {info.name};
    if ~ismember('TRACK', vars)
        if ismember('GSEGS', vars)
            what = 'segmentation results';
        elseif ismember('GMAPS', vars)
            what = 'remapping results';
        else
            what = sprintf('the variables: %s', strjoin(vars, ', '));
        end
        error('results:notracking', ['%s holds %s, not tracking results. ' ...
            'Choose the file with "_tracking_" in its name, in the ' ...
            '"tracking" folder of the output.'], fnm, what);
    end

    %% Load and plot [same settings as tests/hypoquantyl_testing_script.m]
    fprintf('Loading %s ...\n', fin);
    S     = load(fin, 'TRACK');
    track = S.TRACK.converted{1};
    fns   = getConversionFunctions(S.TRACK.raw);
    VVU   = track.Stats.UVEL;
    VRU   = track.Stats.UREGR;

    % Title from the file name: <date>_tracking_<experiment>_<N>genotypes
    [~ , bnm] = fileparts(fin);
    enm = regexp(bnm, '_tracking_(.+?)(_\d+genotypes)?$', 'tokens', 'once');
    if isempty(enm); enm = bnm; else; enm = enm{1}; end

    % A new figure number, not one of the open figures. With no figure open,
    % findall returns an empty placeholder that has no Number property.
    figs = findall(groot, 'Type', 'figure');
    nums = [];
    if ~isempty(figs); nums = [figs.Number]; end
    fidx = max([0 , nums]) + 1;
    rows = [1 , 2 , 1];
    vrng = [0 , 0.3 , 4]; % [min , max , values_to_show]
    rrng = [0 , 8 , 5];   % [min , max , values_to_show]
    fsz  = [5 , 8 , 8];
    fcnv = {2 , fns.frm2hr , fns.hr2frm};
    fblu = 0;

    % Create the figure first: the plotting helper only switches to it
    fig = figure(fidx);
    showTrackingProcessing(VVU, VRU, fixtitle(enm), fidx, ...
        rows, fblu, vrng, rrng, fsz, fcnv);
    drawnow;

    %% Save the plot next to the .mat file
    png = fullfile(fpt, [bnm , '_velocity_regr.png']);
    try
        exportgraphics(fig, png, 'Resolution', 200);
        msg = sprintf('The plot is also saved as:\n%s', png);
    catch perr
        msg = sprintf('The plot could not be saved as an image:\n%s', ...
            perr.message);
    end
    fprintf('%s\n', msg);
    what = 'Velocity and REGR';

    %% Bending, when HypoQuantyl measured it [bending folder next to tracking]
    bfin = strrep(strrep(fin, [filesep 'tracking' filesep], ...
        [filesep 'bending' filesep]), '_tracking_', '_bending_');
    if ~strcmp(bfin, fin) && isfile(bfin)
        B    = load(bfin, 'BEND');
        bfig = plotBending(B.BEND, fixtitle(enm), fidx + 1);
        bpng = fullfile(fpt, [bnm , '_bending.png']);
        try
            exportgraphics(bfig, bpng, 'Resolution', 200);
            msg = sprintf('%s\n%s', msg, bpng);
        catch perr
            msg = sprintf('%s\nThe bending plot could not be saved: %s', ...
                msg, perr.message);
        end
        fprintf('Bending plot: %s\n', bpng);
        what = 'Velocity, REGR and bending';
    end
    uiwait(msgbox({sprintf('%s for %s', what, enm), '', msg}, ...
        ttl, 'modal'));

catch err
    fprintf(2, '%s\n', err.getReport);
    uiwait(errordlg({'Showing the results stopped with an error:', '', ...
        err.message, '', 'Details are in the Command Window.'}, ttl, 'modal'));
end
end

function fig = plotBending(B, ttl, fidx)
%% plotBending: tip angle over time and the curvature map [from hqBendingRust]
fig  = figure(fidx);
clf(fig);
side = B.params.positive;
blue = [0 , 0.35 , 0.8];
np   = 2 * ~isempty(B.tip_angle) + ~isempty(B.curvature);
k    = 0;
if ~isempty(B.tip_angle)
    S = {B.tip_angle , B.tip_angle_relative};
    T = {sprintf('Tip angle (deg, + = %s)', side) , ...
        'Change since the first frame (deg)'};
    for i = 1 : 2
        k = k + 1;
        subplot(1, np, k);
        hold on;
        s  = S{i};
        h  = B.hours(:)';
        ok = ~isnan(s.mean) & ~isnan(s.sem);
        if size(s.per_seedling, 1) > 1
            plot(h, s.per_seedling', 'Color', [0.7 , 0.7 , 0.7]);
        end
        if any(ok)
            fill([h(ok) , fliplr(h(ok))], ...
                [s.mean(ok) + s.sem(ok) , fliplr(s.mean(ok) - s.sem(ok))], ...
                blue, 'FaceAlpha', 0.2, 'EdgeColor', 'none');
        end
        plot(h, s.mean, 'Color', blue, 'LineWidth', 2);
        plot(h([1 , end]), [0 , 0], ':k');
        hold off;
        box on;
        xlim(h([1 , end]));
        xlabel('t (h)');
        ylabel('angle (deg)');
        title({T{i} , ttl}, 'Interpreter', 'none');
    end
end
if ~isempty(B.curvature)
    k = k + 1;
    subplot(1, np, k);
    imagesc(B.hours, B.distance_mm, B.curvature.mean);
    % Blue - white - red: negative, zero, positive
    t   = linspace(0, 1, 128)';
    neg = [33 , 102 , 172] / 255;
    pos = [178 , 24 , 43] / 255;
    cmp = [neg + t * (1 - neg) ; 1 - t * (1 - pos)];
    colormap(gca, cmp);
    set(gca, 'CLim', [-100 , 100]);
    colorbar;
    xlabel('t (h)');
    ylabel('L (mm)');
    title({sprintf('Curvature (deg / mm, + = %s)', side) , ttl}, ...
        'Interpreter', 'none');
end
set(fig, 'Position', [100 , 100 , 450 * max(np, 1) , 420]);
drawnow;
end
