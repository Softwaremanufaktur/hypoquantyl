function R = measureWorkerMemory(varargin)
%% measureWorkerMemory: measure how much RAM one parallel worker needs
% Runs one frame of segmentation and one frame pair of tracking on a single
% parallel worker, in the same order as the pipeline, and records the worker's
% peak memory. Returns a recommended value for 'wmem' in
% hypoquantyl_parameters_script.m.
%
% Worker memory depends on the image size (tracking sends two full frames to a
% worker) and on the models in HQ.mat, not on what the images show. Re-run the
% test when you switch to images of another size or to another HQ.mat.
%
% Works on Linux, macOS and Windows. The operating system is detected
% automatically:
%   Linux:   exact peak, read from /proc/<pid>/status
%   Windows: exact peak, read from the process's PeakWorkingSet64
%   macOS:   no exact peak is available, so memory is sampled every 'dt'
%            seconds; very short spikes can be missed
%
% Any open parallel pool is closed first, so the test worker runs alone.
%
% Usage:
%   R = measureWorkerMemory('images', '/path/to/dataset', 'hq', '/path/to/HQ.mat')
%
% Input (name-value pairs):
%   images: folder with image frames (searched through subfolders: the first
%           folder holding at least two images is used), or a cell array of
%           two image file paths
%   hq: path to HQ.mat. Without it only tracking is measured [default '']
%   npcts: midline points to track. Memory per point does not grow with the
%          number of points, so a few are enough [default 5]
%   margin: safety margin added to the peak [default 0.2, i.e. 20%]
%   cfrac: largest fraction of CPU cores to use, as in the parameters
%          script [default 0.75]
%   dt: seconds between memory samples [default 0.1]
%   keepPool: keep the 1-worker test pool open afterwards [default 0]
%   dsk, dres, symax, itrs, tolf, tolx, dlt: tracking parameters [defaults
%          as in hypoquantyl_parameters_script.m]
%
% Output:
%   R: structure with the measurements (bytes) and the recommended wmem (GB)

%% Parse inputs
args = parseInputs(varargin);
os   = hostOS;
gb   = @(b) b / 1024^3;

switch os
    case 'linux';   mthd = 'exact peak from /proc';
    case 'windows'; mthd = 'exact peak from PeakWorkingSet64';
    case 'mac';     mthd = sprintf(['sampled every %.02f sec, short spikes ' ...
            'can be missed'], args.dt);
end
fprintf('\nWorker memory test [%s: %s]\n', os, mthd);

%% Images and a stand-in midline
% Memory does not depend on where the midline lies, so a straight line through
% the middle of the image stands in for a real one
[fins , nimgs] = findImages(args.images);

% Tracking gets file paths and the worker reads the frames itself, as in the
% pipeline. The first frame is read here only for its size and a crop.
i1    = double(imread(fins{1}));
isz   = size(i1);
fbyt  = numel(i1) * 8;
gimgs = fins(:);
gmids = repmat({straightMidline(isz, 151)}, 2, 1);

fprintf('Images: %s\n        %d frames | %d x %d px | %.01f MB per frame\n', ...
    fileparts(fins{1}), nimgs, isz(2), isz(1), fbyt / 1024^2);

%% Segmentation inputs from HQ.mat
[sargs , simg , smsk , snote] = segmentationInputs(args.hq, i1);
if ~isempty(snote); fprintf('Note: %s\n', snote); end

%% Start a pool with one worker
fprintf('Starting a 1-worker pool...\n');
delete(gcp('nocreate'));
pool = parpool(parcluster, 1, 'IdleTimeout', Inf);
if ~args.keepPool; cln = onCleanup(@() delete(gcp('nocreate'))); end %#ok<NASGU>

wpid = fetchOutputs(parfeval(pool, @feature, 1, 'getpid'));
if wpid == feature('getpid')
    error(['The default cluster profile runs workers as threads in this ' ...
        'MATLAB process, so their memory cannot be measured on its own. ' ...
        'Switch the default profile to Processes (local) and run again.']);
end

base = procMem(wpid, os);
fprintf('Worker at start:     %6.02f GB\n', gb(base));

%% Segmentation: one frame [same call as in hypocotylSegmenter]
[pseg , segok] = deal(NaN , false);
if ~isempty(sargs)
    fprintf('Segmenting one frame...\n');
    f = parfeval(pool, @segmentFullHypocotyl, 1, simg, smsk, sargs{:});
    [pseg , ok , out , err] = watchJob(f, wpid, os, args.dt);
    segok = ok && all(out.isgood);

    if segok
        sres = 'completed';
    elseif ok
        sres = ['stopped early on the stand-in crop: ' ...
            'its peak may be slightly low'];
    else
        sres = ['failed: ' err.message];
    end
    fprintf('Peak, segmentation:  %6.02f GB [%s]\n', gb(pseg), sres);
end

%% Tracking: one frame pair [same call as in trackingFull]
fprintf('Tracking %d points across one frame pair...\n', args.npcts);
f = parfeval(pool, @trackingWholeCurve, 1, gimgs, gmids, args.npcts, ...
    'ifrm', 1, 'ffrm', 1, 'skp', 1, 'dsk', args.dsk, 'dres', args.dres, ...
    'symin', 1, 'symax', args.symax, 'itrs', args.itrs, 'tolf', args.tolf, ...
    'tolx', args.tolx, 'dlt', args.dlt, 'eul', 1, 'par', 0);
[ptrk , trkok , ~ , err] = watchJob(f, wpid, os, args.dt);
if trkok; tres = 'completed'; else; tres = ['failed: ' err.message]; end
fprintf('Peak, tracking:      %6.02f GB [%s]\n', gb(ptrk), tres);

%% Overall peak and recommendation
[~ , pexact] = procMem(wpid, os, true);
peak = max([pseg , ptrk , pexact], [], 'omitnan');
wmem = ceil(gb(peak) * (1 + args.margin) * 10) / 10;

% Count workers as a real run would: with the test worker closed, since its
% memory is handed back as soon as it ends
if args.keepPool
    pnote = ', test worker still open';
else
    delete(gcp('nocreate'));
    pause(2); % give the system a moment to take the memory back
    pnote = '';
end
[nwrk , ncores , memfree] = hqWorkerCount(wmem, args.cfrac);

fprintf('Peak overall:        %6.02f GB\n', gb(peak));
fprintf('\nRecommended wmem:    %6.01f GB [peak + %d%%]\n', ...
    wmem, round(100 * args.margin));
fprintf(['With this wmem, this machine would start %d workers ' ...
    '[%.01f GB free now%s, %d cores].\n'], nwrk, memfree, pnote, ncores);
fprintf('\nSet in hypoquantyl_parameters_script.m:\n    wmem = %.01f;\n\n', wmem);

if ~trkok
    warning(['Tracking did not complete, so the recommendation may be ' ...
        'too low. Check the images and run again.']);
end

%% Output
R = struct('os', os, 'method', mthd, 'images', {fins}, ...
    'imageSize', isz, 'frameBytes', fbyt, 'workerStart', base, ...
    'peakSegmentation', pseg, 'segmentationCompleted', segok, ...
    'peakTracking', ptrk, 'trackingCompleted', trkok, 'peak', peak, ...
    'wmem', wmem, 'workers', nwrk);
end

% ---------------------------------------------------------------------------- %
function os = hostOS
%% hostOS: operating system this MATLAB runs on
if ispc
    os = 'windows';
elseif ismac
    os = 'mac';
else
    os = 'linux';
end
end

function [cur , peak] = procMem(pid, os, exact)
%% procMem: current and peak memory (bytes) of a process; NaN if unknown
% exact: also ask for the exact peak where the system keeps one (slower on
% Windows, so only done once at the end)
if nargin < 3; exact = false; end
[cur , peak] = deal(NaN);
try
    switch os
        case 'linux'
            txt  = fileread(sprintf('/proc/%d/status', pid));
            cur  = kbField(txt, 'VmRSS');
            peak = kbField(txt, 'VmHWM');
        case 'mac'
            [s , out] = system(sprintf('ps -o rss= -p %d', pid));
            if s == 0; cur = str2double(strtrim(out)) * 1024; end
        case 'windows'
            if exact
                cmd = sprintf(['powershell -NoProfile -Command "$p = ' ...
                    'Get-Process -Id %d; Write-Output $p.WorkingSet64 ' ...
                    '$p.PeakWorkingSet64"'], pid);
                [s , out] = system(cmd);
                v = sscanf(out, '%f');
                if s == 0 && numel(v) >= 2; cur = v(1); peak = v(2); end
            else
                % tasklist is quicker for sampling; its number format depends
                % on the locale, so keep only the digits
                cmd       = sprintf('tasklist /FI "PID eq %d" /FO CSV /NH', pid);
                [s , out] = system(cmd);
                tok       = regexp(strtrim(out), '"([^"]*)"$', 'tokens', 'once');
                if s == 0 && ~isempty(tok)
                    cur = str2double(regexprep(tok{1}, '[^0-9]', '')) * 1024;
                end
            end
    end
catch
end
end

function b = kbField(txt, name)
%% kbField: value of a 'Name: N kB' line in /proc/<pid>/status, in bytes
tok = regexp(txt, [name ':\s+(\d+)\s*kB'], 'tokens', 'once');
if isempty(tok); b = NaN; else; b = str2double(tok{1}) * 1024; end
end

function [pk , ok , out , err] = watchJob(f, pid, os, dt)
%% watchJob: sample a worker's memory until its job finishes
[out , err] = deal([]);
pk = procMem(pid, os);
while ~wait(f, 'finished', dt)
    pk = max(pk, procMem(pid, os), 'omitnan');
end
pk = max(pk, procMem(pid, os), 'omitnan');

try
    out = fetchOutputs(f);
    ok  = true;
catch err
    ok  = false;
end
end

function [fins , nimgs] = findImages(images)
%% findImages: two consecutive image files, and how many are in their folder
if iscell(images)
    if numel(images) < 2; error('Give two image paths.'); end
    fins  = images(1 : 2);
    nimgs = 2;
    return;
end

if ~isfolder(images); error('Image folder not found: %s', images); end

exts = {'.tif' , '.tiff' , '.png' , '.jpg' , '.jpeg' , '.bmp'};
L    = dir(fullfile(images, '**', '*'));
L    = L(~[L.isdir]);
[~ , ~ , e] = cellfun(@fileparts, {L.name}, 'UniformOutput', 0);
keep = ismember(lower(e), exts) & ~startsWith({L.name}, '.');
L    = L(keep);

flds = unique({L.folder});
for fi = 1 : numel(flds)
    nms = sort({L(strcmp({L.folder}, flds{fi})).name});
    if numel(nms) >= 2
        fins  = fullfile(flds{fi}, nms(1 : 2));
        nimgs = numel(nms);
        return;
    end
end
error('No folder with at least two images found under %s', images);
end

function mid = straightMidline(isz, npts)
%% straightMidline: vertical stand-in midline through the image centre
y   = linspace(0.3 * isz(1), 0.6 * isz(1), npts)';
mid = [repmat(isz(2) / 2, npts, 1) , y];
end

function [sargs , uimg , lmsk , note] = segmentationInputs(hqpath, img)
%% segmentationInputs: segmentFullHypocotyl options from HQ.mat, plus crops
% Same options as hypocotylSegmenter. Values in HQ.mat take precedence over
% the parameters script defaults, as in HypoQuantyl.
[sargs , uimg , lmsk , note] = deal({} , [] , [] , '');
if isempty(hqpath)
    note = 'no HQ.mat given, so only tracking is measured';
    return;
end

S = load(hqpath);
H = S.HQ;
M = struct;
for f1 = fieldnames(H)'
    for f2 = fieldnames(H.(f1{1}))'
        M.(f2{1}) = H.(f1{1}).(f2{1});
    end
end

need = {'Nb' , 'Nz' , 'pz' , 'Nd' , 'pdp' , 'pdx' , 'pdy' , 'pdw' , 'pm' , ...
    'bpredict' , 'zpredict' , 'cpredict' , 'sopt' , 'mline' , 'mscore' , ...
    'msample' , 'myShps' , 'zoomLvl' , 'mpts' , 'mmth' , 'mparams' , ...
    'stolf' , 'stolx' , 'toFix' , 'bwid' , 'slens' , 'mbuf' , 'scl' , 'href'};
miss = need(~isfield(M, need));
if ~isempty(miss)
    note = sprintf('HQ.mat lacks %s, so only tracking is measured', ...
        strjoin(miss, ', '));
    return;
end

v = @(n,d) getOr(M, n, d);
sargs = {'edate', 'memtest', ...
    'Nb', M.Nb, 'Nz', M.Nz, 'pz', M.pz, 'Nd', M.Nd, 'pdp', M.pdp, ...
    'pdx', M.pdx, 'pdy', M.pdy, 'pdw', M.pdw, 'pm', M.pm, ...
    'bpredict', M.bpredict, 'zpredict', M.zpredict, ...
    'cpredict', M.cpredict, 'sopt', M.sopt, 'mline', M.mline, ...
    'mscore', M.mscore, 'msample', M.msample, 'myShps', M.myShps, ...
    'zoomLvl', M.zoomLvl, 'mpts', M.mpts, 'mmth', M.mmth, ...
    'mparams', M.mparams, 'tolfun', M.stolf, 'tolx', M.stolx, ...
    'toFix', M.toFix, 'bwid', M.bwid, 'nopts', v('nopts', 0), ...
    'dsz', v('dsz', 5), 'smth', v('smth', 5), 'npts', v('npts', 151), ...
    'seg_lengths', M.slens, 'mbuf', M.mbuf, 'scl', M.scl, 'href', M.href, ...
    'par', 0, 'vis', 0, 'fidx', 0, 'sav', 0, 'toFlip', v('flp', []), ...
    'keepBoth', v('keepBoth', 1), 'path2subs', v('path2subs', 2), ...
    'Frame', 1, 'GenotypeName', 'memtest', 'GenotypeIndex', 1, ...
    'SeedlingIndex', 1};

% Stand-in crops the same size as real hypocotyl crops [Seedling SCALESIZE]
sclsz = ([101 , 101] * M.scl) - (M.scl - 1);
isz   = size(img);
side  = round(min(isz(1:2)) / 4);
r0    = round((isz(1) - side) / 2) + 1;
c0    = round((isz(2) - side) / 2) + 1;
uimg  = imresize(img(r0 : r0 + side - 1, c0 : c0 + side - 1), sclsz);
lmsk  = imbinarize(mat2gray(uimg));
end

function x = getOr(S, name, dflt)
%% getOr: field of S if present, otherwise the default
if isfield(S, name); x = S.(name); else; x = dflt; end
end

function args = parseInputs(varargin)
%% Parse input parameters
p = inputParser;
p.addParameter('images', pwd);
p.addParameter('hq', '');
p.addParameter('npcts', 5);
p.addParameter('margin', 0.2);
p.addParameter('cfrac', 0.75);
p.addParameter('dt', 0.1);
p.addParameter('keepPool', 0);

% Tracking parameters [as in hypoquantyl_parameters_script.m]
p.addParameter('dsk', 12);
p.addParameter('dres', 130);
p.addParameter('symax', 1.3);
p.addParameter('itrs', 500);
p.addParameter('tolf', 1e-8);
p.addParameter('tolx', 1e-8);
p.addParameter('dlt', 20);

p.parse(varargin{1}{:});
args = p.Results;
end
