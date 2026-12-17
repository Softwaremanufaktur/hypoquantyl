function [F , T] = hqTrackRust(gimgs, gmids, npcts, varargin)
%% hqTrackRust: track midline points with the Rust tool instead of MATLAB
% Drop-in replacement for trackingWholeCurve: same inputs, same output. The
% tracking runs in the compiled program rust/private/target/release/hq, which
% uses all CPU cores and needs neither the Parallel Computing Toolbox nor the
% Global Optimization Toolbox. Build it once with build_rust.m.
%
% Results are close to trackingWholeCurve's but not identical: MATLAB's
% patternsearch is closed source, so the Rust search can end at a slightly
% different point within the tolerances.
%
% Usage:
%   F = hqTrackRust(gimgs, gmids, npcts, varargin)
%
% Input:
%   gimgs: frames, as image file paths or as images
%   gmids: midline of each frame [N x 2]
%   npcts: total points to track [default 61]
%   varargin: as trackingWholeCurve [ifrm, ffrm, skp, dsk, dres, symin, symax,
%             itrs, tolf, tolx, dlt, eul, par], and:
%       threads: CPU threads to use [default 0 = all]
%       name: seedling name for progress messages [default 'seedling']
%       process: also compute velocity and REGR [trackingProcessor] with
%                these settings: struct with smth, ltrp, othr, vrng, fmax,
%                ki, ni, nlc, lb, ub [default [] = no]
%       info: struct with ExperimentName, GenotypeName, GenotypeIndex and
%             SeedlingIndex, stored in T.Data
%
% Output:
%   F: [nfrms x npcts] cell; each [tracked fraction , stretch , x , y]
%   T: as trackingProcessor returns it [only with 'process']

if nargin < 3 || isempty(npcts); npcts = 61; end
args = parseInputs(varargin);

% Frames as trackingWholeCurve uses them: pairs 1-2, 2-3, ... nfrms-(nfrms+1)
if isempty(args.ffrm)
    nfrms = numel(gimgs) - 1;
else
    nfrms = numel(args.ifrm : args.ffrm);
end
gimgs = gimgs(1 : nfrms + 1);
gmids = gmids(1 : nfrms + 1);

exe = hqRustExe;

% Work files, removed however this ends
tdir = tempname;
mkdir(tdir);
cln  = onCleanup(@() rmdir(tdir, 's')); %#ok<NASGU>

% Images held in memory are written as lossless files for the tool to read
fins = cell(numel(gimgs), 1);
for i = 1 : numel(gimgs)
    if ischar(gimgs{i}) || isstring(gimgs{i})
        fins{i} = char(gimgs{i});
    else
        fins{i} = fullfile(tdir, sprintf('frame%05d.png', i));
        writeFrame(gimgs{i}, fins{i});
    end
end

% Midlines as [x , y] lists
mids = cellfun(@(m) double(m(:, 1:2)), gmids(:), 'UniformOutput', 0);

params = struct('npcts', npcts, 'dsk', args.dsk, 'dres', args.dres, ...
    'symin', args.symin, 'symax', args.symax, 'itrs', args.itrs, ...
    'tolf', args.tolf, 'tolx', args.tolx, 'dlt', args.dlt, ...
    'eul', logical(args.eul));
sdl    = struct('name', args.name, 'images', {fins}, 'midlines', {mids});
job    = struct('params', params, 'seedlings', {{sdl}});
if ~isempty(args.process)
    kp     = args.process;
    kp.nlc = logical(kp.nlc);
    job.kinematics = kp;
end

jfin = fullfile(tdir, 'job.json');
rfin = fullfile(tdir, 'result.json');
fid  = fopen(jfin, 'w', 'n', 'UTF-8'); % paths may hold any characters
fprintf(fid, '%s', jsonencode(job));
fclose(fid);

cmd = sprintf('"%s" track "%s" "%s"', exe, jfin, rfin);
% MATLAB points programs it starts at its own libraries; clear that
if ~ispc; cmd = ['env -u LD_LIBRARY_PATH -u DYLD_LIBRARY_PATH ' , cmd]; end
if args.threads > 0; cmd = sprintf('%s --threads %d', cmd, args.threads); end
if ispc; cmd = ['"' , cmd , '"']; end % cmd.exe strips one pair of quotes
st = system(cmd, '-echo');
if st ~= 0 || ~isfile(rfin)
    error('hqTrackRust:run', 'The Rust tracking tool stopped with an error [see above].');
end

R = jsondecode(fileread(rfin));
s = R.seedlings(1);
if ~isempty(s.error)
    error('hqTrackRust:seedling', 'Rust tracking failed: %s', s.error);
end

A = reshape(s.data, 4, s.points, s.pairs);
F = cell(s.pairs, s.points);
for frm = 1 : s.pairs
    for pct = 1 : s.points
        F{frm,pct} = A(:,pct,frm)';
    end
end

T = [];
if ~isempty(args.process) && ~isfield(s, 'kinematics')
    error('hqTrackRust:outdated', ['The Rust tool gave no velocity and REGR: ' ...
        'it is older than HypoQuantyl.\nOpen build_rust.m and press Run, then ' ...
        'start again.']);
end
if ~isempty(args.process)
    T = buildT(F, s.kinematics, npcts, args.process, args.info);
end
end

function T = buildT(F, K, npcts, kp, info)
%% buildT: the structure trackingProcessor returns, from the Rust results
mat   = @(m) reshape(m.data, m.rows, m.cols);
nfrms = size(F, 1);
lsrc  = mat(K.lsrc);
ltrg  = mat(K.ltrg);
ldif  = ltrg - lsrc;
fits  = reshape(K.fits, [], 4); % jsondecode gives [nfits x 4]

pstat = struct('Experiment', info.ExperimentName, 'Genotype', info.GenotypeName, ...
    'GenoIndex', info.GenotypeIndex, 'SeedIndex', info.SeedlingIndex, ...
    'Frames', nfrms, 'Tracks', npcts);
pinn  = struct('Percentages', 0 : 1 / (npcts - 1) : 1, 'Window', kp.vrng, ...
    'Fmax', kp.fmax, 'K', kp.ki, 'N', kp.ni, 'Pthresh', kp.othr);

pout.Misc.stretch  = cellfun(@(x) x(2), F)';
pout.Misc.coords   = cellfun(@(x) x(3:4), F, 'UniformOutput', false)';
pout.Percent.src   = mat(K.psrc);
pout.Percent.trg   = mat(K.ptrg);
pout.Arclength.src = lsrc;
pout.Arclength.trg = ltrg;
pout.Params        = arrayfun(@(i) fits(i,:), (1 : size(fits,1))', ...
    'UniformOutput', 0);
pout.Profile       = arrayfun(@(t) [ltrg(:,t) , ldif(:,t)], 1 : nfrms, ...
    'UniformOutput', 0);
pout.Velocity      = mat(K.velocity);
pout.REGR          = mat(K.regr);

T = struct('Data', pstat, 'Input', pinn, 'Output', pout);
end

function writeFrame(img, fout)
%% writeFrame: write an image losslessly with its exact values
if all(img(:) == round(img(:))) && min(img(:)) >= 0
    if max(img(:)) <= 255
        imwrite(uint8(img), fout);
        return;
    elseif max(img(:)) <= 65535
        imwrite(uint16(img), fout);
        return;
    end
end
error('hqTrackRust:image', ['Images in memory must hold whole numbers ' ...
    'from 0 to 65535 to be passed to the Rust tool. Pass file paths instead.']);
end

function args = parseInputs(varargin)
%% Parse input parameters
p = inputParser;
p.addOptional('ifrm', 1);
p.addOptional('ffrm', []);
p.addOptional('skp', 1);
p.addOptional('dsk', 12);
p.addOptional('dres', 130);
p.addOptional('symin', 1.0);
p.addOptional('symax', 1.3);
p.addOptional('itrs', 500);
p.addOptional('tolf', 1e-8);
p.addOptional('tolx', 1e-8);
p.addOptional('dlt', 20);
p.addOptional('eul', 1);
p.addOptional('par', 0);
p.addOptional('threads', 0);
p.addOptional('name', 'seedling');
p.addOptional('process', []);
p.addOptional('info', struct('ExperimentName', 'experiment', ...
    'GenotypeName', 'genotype', 'GenotypeIndex', 0, 'SeedlingIndex', 0));
p.parse(varargin{1}{:});
args = p.Results;
end
