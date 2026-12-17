function HSEG = hqSegmentRust(uimgs, lmsks, info, varargin)
%% hqSegmentRust: segmentFullHypocotyl for many frames with the Rust tool
% Runs the upper and lower hypocotyl segmentation of every frame in one call
% to the Rust tool [hq segment], in parallel on all cores, and returns the
% same structures segmentFullHypocotyl gives.
%
% The Rust tool reads the models from rust/export, which export_for_rust.m
% writes once from HQ.mat. Only nopts = 0 [no optimizer] is ported.
%
% Usage:
%   HSEG = hqSegmentRust(uimgs, lmsks, info, varargin)
%
% Input:
%   uimgs: cell array of upper hypocotyl images [empty for none]
%   lmsks: cell array of lower hypocotyl masks [empty for none]
%   info: struct array [one per frame] with GenotypeName, GenotypeIndex,
%         SeedlingIndex and Frame
%   varargin: 'toFlip' [[] to detect], 'keepBoth', 'nopts', 'dsz', 'smth',
%             'npts', 'threads' [0 for all cores], 'models' [folder]
%
% Output:
%   HSEG: cell array of segmentFullHypocotyl outputs, one per frame
%

args = parseInputs(varargin);
nfrm = numel(uimgs);
if numel(lmsks) ~= nfrm || numel(info) ~= nfrm
    error('hqSegmentRust:input', 'uimgs, lmsks and info must have one entry per frame.');
end
if args.nopts > 0
    error('hqSegmentRust:nopts', ['The Rust segmentation has no optimizer: set ' ...
        'nopts = 0 in hypoquantyl_parameters_script.m, or rustseg = 0.']);
end

exe   = hqRustExe;
hqdir = fileparts(fileparts(fileparts(mfilename('fullpath'))));
mdir  = args.models;
if isempty(mdir); mdir = fullfile(hqdir, 'rust', 'export'); end
if ~isfile(fullfile(mdir, 'models.json'))
    error('hqSegmentRust:models', ['The models for the Rust segmentation are ' ...
        'missing:\n%s\n\nOpen export_for_rust.m in the HypoQuantyl folder and ' ...
        'press Run once, or set rustseg = 0 in hypoquantyl_parameters_script.m.'], ...
        fullfile(mdir, 'models.json'));
end

tdir = tempname;
mkdir(tdir);
cln  = onCleanup(@() rmdir(tdir, 's')); %#ok<NASGU>

% Images go to one binary file [float64, column-major]
dfin = fullfile(tdir, 'images.bin');
fid  = fopen(dfin, 'w', 'ieee-le');
off  = 0;
frms = cell(nfrm, 1);
for i = 1 : nfrm
    frms{i} = struct('upper', slot(uimgs{i}), 'lower', slot(lmsks{i}));
end
fclose(fid);

% jsonencode writes NaN as null [and [] as an empty list]
if isempty(args.toFlip); flp = NaN; else; flp = logical(args.toFlip); end
params = struct('keep_both', logical(args.keepBoth), 'flp', flp, ...
    'nopts', args.nopts, 'dsz', args.dsz, 'smth', args.smth, 'npts', args.npts);
job    = struct('models', mdir, 'data', dfin, 'params', params, ...
    'frames', {frms});

jfin = fullfile(tdir, 'job.json');
rfin = fullfile(tdir, 'result.json');
jid  = fopen(jfin, 'w', 'n', 'UTF-8');
fprintf(jid, '%s', jsonencode(job));
fclose(jid);

cmd = sprintf('"%s" segment "%s" "%s"', exe, jfin, rfin);
if ~ispc; cmd = ['env -u LD_LIBRARY_PATH -u DYLD_LIBRARY_PATH ' , cmd]; end
if args.threads > 0; cmd = sprintf('%s --threads %d', cmd, args.threads); end
if ispc; cmd = ['"' , cmd , '"']; end % cmd.exe strips one pair of quotes
st = system(cmd, '-echo');
if st ~= 0 || ~isfile(rfin)
    error('hqSegmentRust:run', 'The Rust segmentation stopped with an error [see above].');
end

R = jsondecode(fileread(rfin));
F = R.frames;
HSEG = cell(nfrm, 1);
for i = 1 : nfrm
    if iscell(F); f = F{i}; else; f = F(i); end
    HSEG{i} = toOutput(f, info(i), args.keepBoth);
end

    function s = slot(img)
        %% slot: write one image and say where it is
        if isempty(img); s = NaN; return; end % null: no image
        fwrite(fid, double(img(:)), 'float64');
        s   = struct('rows', size(img,1), 'cols', size(img,2), 'offset', off);
        off = off + numel(img);
    end
end

function out = toOutput(f, fi, keepBoth)
%% toOutput: the structure segmentFullHypocotyl returns
u = f.upper;
l = f.lower;
blank = struct('z', [], 'c', [], 'm', [], 'b', [], 'g', []);

% Upper hypocotyl
if isempty(u.error)
    toFlip = logical(u.to_flip);
    init   = prediction(u.init);
    opt    = prediction(u.opt);
    if keepBoth && ~isempty(u.flp); flp = prediction(u.flp); else; flp = []; end
    uerr   = [];
    ugood  = true;
else
    [toFlip , flp] = deal([]);
    [init , opt]   = deal(blank);
    if keepBoth; flp = blank; end
    uerr  = MException('hqSegmentRust:upper', '%s', u.error);
    ugood = false;
    fprintf(2, '\n[Rust] Upper hypocotyl %s | seedling %d | frame %d: %s\n\n', ...
        fi.GenotypeName, fi.SeedlingIndex, fi.Frame, u.error);
end
uinfo = struct('GenotypeName', fi.GenotypeName, 'GenotypeIndex', fi.GenotypeIndex, ...
    'SeedlingIndex', fi.SeedlingIndex, 'Frame', fi.Frame, 'toFlip', toFlip);
uhyp  = struct('info', uinfo, 'init', init, 'opt', opt, 'flp', flp, ...
    'err', uerr, 'isgood', ugood);

% Lower hypocotyl
if isempty(l.error)
    [lc , lm] = deal(l.c, l.m);
    lerr  = [];
    lgood = true;
else
    [lc , lm] = deal([]);
    lerr  = MException('hqSegmentRust:lower', '%s', l.error);
    lgood = false;
    fprintf(2, '\n[Rust] Lower hypocotyl %s | seedling %d | frame %d: %s\n\n', ...
        fi.GenotypeName, fi.SeedlingIndex, fi.Frame, l.error);
end
linfo = struct('GenotypeName', fi.GenotypeName, 'GenotypeIndex', fi.GenotypeIndex, ...
    'SeedlingIndex', fi.SeedlingIndex, 'Frame', fi.Frame);
lhyp  = struct('info', linfo, 'c', lc, 'm', lm, 'err', lerr, 'isgood', lgood);

out = struct('info', uhyp.info, 'uhyp', uhyp, 'lhyp', lhyp, ...
    'err', [uerr , lerr], 'isgood', [ugood , lgood]);
end

function p = prediction(s)
%% prediction: z, c, m, b and g of one direction
g = s.g;
if isempty(g); g = Inf; end % JSON has no Inf
p = struct('z', s.z, 'c', s.c, 'm', s.m, 'b', s.b, 'g', g);
end

function args = parseInputs(varargin)
p = inputParser;
p.addParameter('toFlip', []);
p.addParameter('keepBoth', 0);
p.addParameter('nopts', 0);
p.addParameter('dsz', 5);
p.addParameter('smth', 5);
p.addParameter('npts', 151);
p.addParameter('threads', 0);
p.addParameter('models', '');
p.parse(varargin{1}{:});
args = p.Results;
end
