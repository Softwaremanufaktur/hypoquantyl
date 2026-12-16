%% run_memory_test: one-click RAM test for parallel workers
% Open this file in MATLAB and press the green Run button. No typing needed.
%
% It will:
%   1. Add HypoQuantyl to the MATLAB path
%   2. Ask for the folder with the image frames, then for HQ.mat
%   3. Run tests/measureWorkerMemory.m (takes a few minutes)
%   4. Show the recommended wmem and offer to write it into
%      hypoquantyl_parameters_script.m
%
% The folders picked are remembered for the next run. Results are left in the
% variable R in the workspace.

oldpath = path; % put back when done
try
    %% 1) Add HypoQuantyl to the MATLAB path [without the .git folder]
    hqdir = fileparts(mfilename('fullpath'));
    if isempty(hqdir); hqdir = pwd; end
    hqpth = strsplit(genpath(hqdir), pathsep);
    hqpth = hqpth(~cellfun(@isempty, hqpth) & ...
        ~contains(hqpth, [filesep '.git']));
    addpath(strjoin(hqpth, pathsep));
    fprintf('Added HypoQuantyl to the MATLAB path: %s\n', hqdir);

    %% 2) Pick the image folder and HQ.mat [start where we were last time]
    idir0 = getpref('HypoQuantyl', 'memtestImages', hqdir);
    hqf0  = getpref('HypoQuantyl', 'memtestHQ', hqdir);
    if ~isfolder(idir0); idir0 = hqdir; end

    % macOS hides dialog titles, so say what comes next first
    uiwait(msgbox({'You will be asked for two things:', '', ...
        '1. The folder with the image frames', ...
        '2. The HQ.mat file with the models', '', ...
        'Then the test runs for a few minutes.'}, ...
        'Worker memory test', 'modal'));

    idir = uigetdir(idir0, '1. Choose the folder with the image frames');
    if isequal(idir, 0); error('memtest:cancel', 'No image folder chosen.'); end
    setpref('HypoQuantyl', 'memtestImages', idir);

    [hqnm , hqpt] = uigetfile({'*.mat', 'MAT-files (*.mat)'}, ...
        '2. Choose HQ.mat', hqf0);
    if isequal(hqnm, 0); error('memtest:cancel', 'No HQ.mat chosen.'); end
    hqf = fullfile(hqpt, hqnm);
    setpref('HypoQuantyl', 'memtestHQ', hqf);

    %% 3) Run the test
    R = measureWorkerMemory('images', idir, 'hq', hqf);

    %% 4) Offer to write the recommended wmem into the parameters script
    pfile = fullfile(hqdir, 'hypoquantyl_parameters_script.m');
    msg   = {sprintf('Recommended wmem: %.1f GB', R.wmem), ...
        sprintf('(peak %.2f GB + %d%% margin)', R.peak / 1024^3, 20), '', ...
        sprintf('This machine would start %d workers with it.', R.workers), ...
        '', 'Set wmem in hypoquantyl_parameters_script.m?'};
    if ~R.trackingCompleted
        msg = [msg , {'', 'Warning: tracking did not complete, so the', ...
            'value may be too low. See the Command Window.'}];
    end

    if strcmp(questdlg(msg, 'Worker memory test', 'Yes', 'No', 'Yes'), 'Yes')
        % Replace only the value on the wmem line, keeping its comment
        txt = fileread(pfile);
        if contains(txt, sprintf('\r\n')); eol = sprintf('\r\n'); else; eol = newline; end
        lns = splitlines(txt);
        li  = find(~cellfun(@isempty, regexp(lns, '^\s*wmem\s*=', 'once')), 1);
        if isempty(li)
            error('memtest:noline', ['No "wmem = ..." line found in %s. ' ...
                'Set wmem = %.1f by hand.'], pfile, R.wmem);
        end

        tok     = regexp(lns{li}, '^(\s*wmem\s*=\s*)[^;%]*(.*)$', 'tokens', 'once');
        lns{li} = [tok{1} , sprintf('%.1f', R.wmem) , tok{2}];

        fid = fopen(pfile, 'w');
        if fid < 0
            error('memtest:write', ['Could not write %s. ' ...
                'Set wmem = %.1f by hand.'], pfile, R.wmem);
        end
        fprintf(fid, '%s', strjoin(lns, eol));
        fclose(fid);

        fprintf('Set wmem = %.1f in %s\n', R.wmem, pfile);
        uiwait(msgbox(sprintf('Done: wmem = %.1f is now set in\n%s', ...
            R.wmem, pfile), 'Worker memory test', 'modal'));
    end

catch err
    if strcmp(err.identifier, 'memtest:cancel')
        fprintf('Memory test cancelled: %s\n', err.message);
    else
        fprintf(2, '%s\n', err.getReport);
        uiwait(errordlg({'The memory test stopped with an error:', '', ...
            err.message, '', 'Details are in the Command Window.'}, ...
            'Worker memory test', 'modal'));
    end
end

% Put the MATLAB search path back as it was, so HypoQuantyl's functions
% cannot get in the way of other projects
path(oldpath);
