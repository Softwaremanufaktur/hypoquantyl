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
    uiwait(msgbox({sprintf('Velocity and REGR for %s', enm), '', msg}, ...
        ttl, 'modal'));

catch err
    fprintf(2, '%s\n', err.getReport);
    uiwait(errordlg({'Showing the results stopped with an error:', '', ...
        err.message, '', 'Details are in the Command Window.'}, ttl, 'modal'));
end
end
