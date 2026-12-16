%% run_profile: one-click profiling run of HypoQuantyl
% Open this file in MATLAB and press the green Run button.
%
% It will:
%   1. Ask for the sample data zip (single_seedling.zip) and HQ.mat
%   2. Make a 'profiling' folder in the HypoQuantyl folder, unzip the sample
%      data into it, and keep only the first frames of each image stack
%   3. Run HypoQuantyl on them without parallel workers (the profiler cannot
%      see inside workers) and record where the time goes
%   4. Save the report as profiling/profile_report.zip and open it
%
% Your own hypoquantyl_parameters_script.m is not changed: the run uses a copy
% in the profiling folder with only the data path, sample set and parallel
% setting changed. The profiling folder is not tracked by git.

% Number of frames to keep per image stack [more frames: longer run]
nkeep = 10;

oldpath = path; % put back when done
odir0 = pwd;
try
    %% Add HypoQuantyl to the MATLAB path [without the .git folder]
    hqdir = fileparts(mfilename('fullpath'));
    if isempty(hqdir); hqdir = pwd; end
    hqpth = strsplit(genpath(hqdir), pathsep);
    hqpth = hqpth(~cellfun(@isempty, hqpth) & ...
        ~contains(hqpth, [filesep '.git']));
    addpath(strjoin(hqpth, pathsep));
    ttl = 'Profiling run';

    %% 1) Pick the sample data zip and HQ.mat [start where we were last time]
    zip0 = getpref('HypoQuantyl', 'profileZip', hqdir);
    hqf0 = getpref('HypoQuantyl', 'memtestHQ', hqdir);

    % macOS hides dialog titles, so say what comes next first
    uiwait(msgbox({'You will be asked for two things:', '', ...
        '1. The sample data zip (single_seedling.zip)', ...
        '2. The HQ.mat file with the models'}, ttl, 'modal'));

    [znm , zpt] = uigetfile({'*.zip', 'Zip files (*.zip)'}, ...
        '1. Choose single_seedling.zip', zip0);
    if isequal(znm, 0); error('profile:cancel', 'No zip file chosen.'); end
    zfile = fullfile(zpt, znm);
    setpref('HypoQuantyl', 'profileZip', zfile);

    [hqnm , hqpt] = uigetfile({'*.mat', 'MAT-files (*.mat)'}, ...
        '2. Choose HQ.mat', hqf0);
    if isequal(hqnm, 0); error('profile:cancel', 'No HQ.mat chosen.'); end
    hqf = fullfile(hqpt, hqnm);
    setpref('HypoQuantyl', 'memtestHQ', hqf);

    %% 2) Build the profiling folder with a reduced dataset
    pdir = fullfile(hqdir, 'profiling');
    ddir = fullfile(pdir, 'data');
    if isfolder(ddir); rmdir(ddir, 's'); end
    mkdir(ddir);

    fprintf('Unzipping %s ...\n', zfile);
    unzip(zfile, ddir);

    % Drop macOS leftovers [__MACOSX folders, ._ and .DS_Store files]
    L = dir(fullfile(ddir, '**', '*'));
    for li = 1 : numel(L)
        p = fullfile(L(li).folder, L(li).name);
        if L(li).isdir && strcmp(L(li).name, '__MACOSX') && isfolder(p)
            rmdir(p, 's');
        elseif ~L(li).isdir && startsWith(L(li).name, '.') && isfile(p)
            delete(p);
        end
    end

    % The zip's top folder is the sample set name [e.g. 'single']
    T = dir(ddir);
    T = T([T.isdir] & ~startsWith({T.name}, '.'));
    if numel(T) ~= 1
        error('profile:zip', ['Expected one top folder in %s (such as ' ...
            '''single''), found %d.'], znm, numel(T));
    end
    tset = T.name;

    % Keep only the first nkeep frames of each image stack
    exts = {'.tif' , '.tiff' , '.png' , '.jpg' , '.jpeg' , '.bmp'};
    L    = dir(fullfile(ddir, tset, '**', '*'));
    L    = L(~[L.isdir]);
    [~ , ~ , e] = cellfun(@fileparts, {L.name}, 'UniformOutput', 0);
    L    = L(ismember(lower(e), exts));
    flds = unique({L.folder});
    for fi = 1 : numel(flds)
        nms = sort({L(strcmp({L.folder}, flds{fi})).name});
        for ni = nkeep + 1 : numel(nms)
            delete(fullfile(flds{fi}, nms{ni}));
        end
        fprintf('Kept %d of %d frames in %s\n', min(nkeep, numel(nms)), ...
            numel(nms), flds{fi});
    end

    % HypoQuantyl reads HQ.mat from the data folder
    fprintf('Copying HQ.mat ...\n');
    copyfile(hqf, fullfile(ddir, 'HQ.mat'));

    % Copy of the parameters script with only these settings changed
    pfile = fullfile(hqdir, 'hypoquantyl_parameters_script.m');
    txt   = fileread(pfile);
    if contains(txt, sprintf('\r\n')); eol = sprintf('\r\n'); else; eol = newline; end
    lns = splitlines(txt);
    lns = setParam(lns, 'tset', quoteStr(tset));
    lns = setParam(lns, 'path_to_data', quoteStr(ddir));
    lns = setParam(lns, 'par', '0');
    lns = setParam(lns, 'odir', quoteStr(pdir));
    lns = setParam(lns, 'hqnm', quoteStr('HQ.mat'));
    fid = fopen(fullfile(pdir, 'hypoquantyl_parameters_script.m'), 'w');
    if fid < 0; error('profile:write', 'Could not write to %s', pdir); end
    fprintf(fid, '%s', strjoin(lns, eol));
    fclose(fid);

    %% 3) Run HypoQuantyl under the profiler
    q = questdlg({sprintf('Ready to profile %d frames without parallel.', nkeep), ...
        '', 'This can take 30 to 60 minutes or more on a laptop.', ...
        'MATLAB shows "Busy" while it runs.', '', 'Start now?'}, ...
        ttl, 'Start', 'Cancel', 'Start');
    if ~strcmp(q, 'Start'); error('profile:cancel', 'Profiling not started.'); end

    % Run from the profiling folder, so HypoQuantyl picks up the copied
    % parameters script [the current folder comes first]
    cd(pdir);
    if ~strcmp(which('hypoquantyl_parameters_script'), ...
            fullfile(pdir, 'hypoquantyl_parameters_script.m'))
        error('profile:params', ['MATLAB does not pick up the parameters ' ...
            'script copy in %s.'], pdir);
    end

    tr = tic;
    profile clear;
    profile on;
    runerr = [];
    try
        HQ = HypoQuantyl; %#ok<NASGU>
    catch runerr
    end
    profile off;
    fprintf('Run took %.01f min\n', toc(tr) / 60);

    %% 4) Save and open the report [also when the run stopped early]
    rdir = fullfile(pdir, 'profile_report');
    rzip = fullfile(pdir, 'profile_report.zip');
    if isfolder(rdir); rmdir(rdir, 's'); end
    profsave(profile('info'), rdir);
    zip(rzip, rdir);
    cd(odir0);
    profile viewer;

    if isempty(runerr)
        msg = sprintf(['Done! The profile report is saved here:\n%s\n\n' ...
            'Send this file to whoever is looking into the performance. ' ...
            'The report is also open in the Profiler window.'], rzip);
        uiwait(msgbox(msg, ttl, 'modal'));
    else
        fprintf(2, '%s\n', runerr.getReport);
        uiwait(msgbox({'HypoQuantyl stopped with an error, but the profile', ...
            'up to that point was saved here:', rzip, '', runerr.message, ...
            '', 'Details are in the Command Window.'}, ttl, 'modal'));
    end

catch err
    cd(odir0);
    if strcmp(err.identifier, 'profile:cancel')
        fprintf('Profiling cancelled: %s\n', err.message);
    else
        fprintf(2, '%s\n', err.getReport);
        uiwait(errordlg({'Profiling stopped with an error:', '', ...
            err.message, '', 'Details are in the Command Window.'}, ...
            'Profiling run', 'modal'));
    end
end

% Put the MATLAB search path back as it was, so HypoQuantyl's functions
% cannot get in the way of other projects
path(oldpath);

function lns = setParam(lns, name, val)
%% setParam: set 'name = value;' on the first uncommented line for name
li = find(~cellfun(@isempty, regexp(lns, ['^\s*' name '\s*='], 'once')), 1);
if isempty(li)
    error('profile:param', ['No "%s = ..." line found in ' ...
        'hypoquantyl_parameters_script.m.'], name);
end
tok     = regexp(lns{li}, ['^(\s*' name '\s*=\s*)[^;%]*(.*)$'], 'tokens', 'once');
lns{li} = [tok{1} , val , tok{2}];
end

function s = quoteStr(s)
%% quoteStr: MATLAB character vector literal for s
s = ['''' , strrep(s, '''', '''''') , ''''];
end
