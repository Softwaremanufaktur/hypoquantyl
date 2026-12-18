function C = compare_hq_run(trkfile, hqdir)
%% compare_hq_run: compare the results of hq run with those of HypoQuantyl.m
%
% Usage:
%   compare_hq_run                     % asks for both with file dialogs
%   C = compare_hq_run(trkfile, hqdir)
%
% Input:
%   trkfile: MATLAB tracking results, saved by HypoQuantyl.m [sav = 1] as
%            <odir>/output/<date>/tracking/<date>_tracking_<name>_<n>genotypes.mat
%            [odir = pwd: the Current Folder when HypoQuantyl was run]
%   hqdir:   hq run's output folder of the same genotype
%            [hq_output/<genotype>, next to the settings file]
%
% Output:
%   C: the differences [also printed]
%
% Compared:
%   - midlines on the frames, if the remapping results sit next to the
%     tracking results [<date>/remapping/<date>_remapping_<...>.mat]:
%     these should agree to about 1e-4 px
%   - midline lengths [mm]
%   - average velocity and REGR maps [show_results.m] and their standard
%     errors: close, not identical, because the point tracking differs a
%     little [see rust/README.md, "Results: close, not identical"]

hqroot = fileparts(mfilename('fullpath'));
addpath(fullfile(hqroot, 'helpers', 'filesort'));

%% Files
if nargin < 1 || isempty(trkfile)
    f0 = getpref('HypoQuantyl', 'resultsFile', pwd);
    [fnm , fpt] = uigetfile({'*.mat', 'MAT-files (*.mat)'}, ...
        'MATLAB tracking result (..._tracking_....mat)', f0);
    if isequal(fnm, 0); fprintf('No file chosen.\n'); C = []; return; end
    trkfile = fullfile(fpt, fnm);
end
if nargin < 2 || isempty(hqdir)
    hqdir = uigetdir(fileparts(trkfile), ...
        'hq run output of the same genotype (hq_output/<genotype>)');
    if isequal(hqdir, 0); fprintf('No folder chosen.\n'); C = []; return; end
end
if ~isfile(fullfile(hqdir, 'results.json'))
    error('compare_hq_run:hq', 'No results.json in %s', hqdir);
end

fprintf('MATLAB: %s\nhq:     %s\n\n', trkfile, hqdir);
S = load(trkfile, 'TRACK');
T = S.TRACK.converted{1};
R = hqReadResults(hqdir);
C = struct;

%% Midlines and their lengths
rmfile = strrep(strrep(trkfile, [filesep 'tracking' filesep], ...
    [filesep 'remapping' filesep]), '_tracking_', '_remapping_');
pix_per_mm = R.settings.units.pix_per_mm;
seeds      = R.seedlings;
if iscell(seeds); seeds = [seeds{:}]; end
if ~isfile(rmfile) && isfolder(fileparts(rmfile))
    % Renamed tracking file [e.g. a suffix added]: ask, don't guess, because
    % a later run on the same day overwrites the remapping file
    fprintf('No remapping results at\n  %s\n', rmfile);
    [fnm , fpt] = uigetfile({'*.mat', 'MAT-files (*.mat)'}, ...
        'Remapping result of the SAME run (Cancel: skip midlines)', ...
        [fileparts(rmfile) filesep]);
    if ~isequal(fnm, 0); rmfile = fullfile(fpt, fnm); end
    fprintf('\n');
end
if isfile(rmfile)
    fprintf('Remapping: %s\n', rmfile);
    M     = load(rmfile, 'GMAPS');
    gmap  = M.GMAPS{1};
    [nfrm , nsdl] = size(gmap);
    fprintf('Midlines [%d frames, %d seedling(s) in MATLAB, %d in hq]\n', ...
        nfrm, nsdl, numel(seeds));
    if nsdl ~= numel(seeds)
        fprintf(2, '  Different numbers of seedlings: compared by number\n');
    end
    C.midline_px = nan(nfrm, min(nsdl, numel(seeds)));
    C.length_mm  = nan(nfrm, min(nsdl, numel(seeds)), 2);
    for si = 1 : size(C.midline_px, 2)
        hm = seeds(si).midlines;
        for fi = 1 : nfrm
            mm = gmap(fi, si).m;
            if isempty(mm) || isempty(hm) || size(hm, 3) < fi; continue; end
            h = hm(:, :, fi);
            if ~isequal(size(h), size(mm)); continue; end
            C.midline_px(fi, si)   = max(sqrt(sum((h - mm) .^ 2, 2)));
            C.length_mm(fi, si, 1) = arclen(mm) / pix_per_mm;
            C.length_mm(fi, si, 2) = arclen(h) / pix_per_mm;
        end
        d = C.midline_px(:, si);
        l = squeeze(C.length_mm(:, si, :));
        fprintf(['  Seedling %d: largest distance %.2g px [median %.2g px] | ' ...
            'length %.3f to %.3f mm, largest difference %.2g mm | %d of %d ' ...
            'frames compared\n'], si, max(d), median(d(~isnan(d))), ...
            min(l(:,1)), max(l(:,1)), max(abs(l(:,1) - l(:,2))), ...
            sum(~isnan(d)), nfrm);
    end
    fprintf('\n');
else
    fprintf(['Midlines: not compared, no remapping results at\n  %s\n\n'], ...
        rmfile);
end

%% Velocity and REGR [mm / h and % / h]
if ~isstruct(R.stats)
    fprintf(2, 'hq has no average velocity and REGR [it stopped: %s]\n', ...
        char(string(R.error)));
    return;
end
pairs = {'UVEL' , 'velocity' , 'mm / h' ; 'UREGR' , 'regr' , '% / h' ; ...
    'EVEL' , 'velocity_sem' , 'mm / h' ; 'EREGR' , 'regr_sem' , '% / h'};
fprintf('Average maps [MATLAB vs hq]\n');
for k = 1 : size(pairs, 1)
    a = T.Stats.(pairs{k,1});
    if iscell(a); a = a{1}; end
    b = R.stats.(pairs{k,2});
    if ~isequal(size(a), size(b))
        fprintf(2, '  %-13s sizes differ: %s vs %s\n', pairs{k,2}, ...
            mat2str(size(a)), mat2str(size(b)));
        n = min(size(a), size(b));
        a = a(1:n(1), 1:n(2));
        b = b(1:n(1), 1:n(2));
    end
    rng = max(abs(a(:)));
    d   = abs(a(:) - b(:));
    if all(a(:) == 0) && all(b(:) == 0)
        cc = 1;
    else
        ok = ~isnan(a(:)) & ~isnan(b(:));
        cc = corrcoef(a(ok), b(ok));
        cc = cc(1, 2);
    end
    C.(pairs{k,2}) = struct('max_diff', max(d), 'mean_diff', mean(d(~isnan(d))), ...
        'largest_value', rng, 'correlation', cc);
    fprintf(['  %-13s largest difference %.3g %s [%.1f%% of the largest value ' ...
        '%.3g] | mean difference %.3g | correlation %.4f\n'], pairs{k,2}, ...
        max(d), pairs{k,3}, 100 * max(d) / max(rng, eps), rng, ...
        mean(d(~isnan(d))), cc);
end

%% Side by side
figure('Name', 'MATLAB vs hq run');
ttl = {'Velocity, MATLAB' , 'Velocity, hq' , 'REGR, MATLAB' , 'REGR, hq'};
mps = {T.Stats.UVEL , R.stats.velocity , T.Stats.UREGR , R.stats.regr};
clm = {[0 0.3] , [0 0.3] , [0 8] , [0 8]};
for k = 1 : 4
    m = mps{k};
    if iscell(m); m = m{1}; end
    subplot(2, 2, k);
    imagesc(m);
    colormap jet;
    set(gca, 'CLim', clm{k});
    colorbar;
    title(ttl{k});
    xlabel('window');
    ylabel('distance from apex [row]');
end
fprintf(['\nMidlines should agree to about 1e-4 px. Velocity and REGR ' ...
    'should look the same with a correlation near 1, but are not identical.\n']);
end

function l = arclen(p)
%% Length of a polyline
l = sum(sqrt(sum(diff(p, 1, 1) .^ 2, 2)));
end
