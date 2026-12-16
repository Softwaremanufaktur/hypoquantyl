function [nwrk , ncores , avail] = hqWorkerCount(wmem, cfrac, rsv)
%% hqWorkerCount: number of parallel workers that fit in cores and free RAM
% Caps the worker count by both the CPU cores and the memory available, so
% that a parallel pool does not push the machine into swap.
%
% Usage:
%   [nwrk , ncores , avail] = hqWorkerCount(wmem, cfrac, rsv)
%
% Input:
%   wmem: estimated memory needed per worker, in GB [default 2]
%   cfrac: largest fraction of physical cores to use [default 0.75]
%   rsv: memory kept free for the main MATLAB session and the system, in GB
%        [default 1]. The main session is already running, so its current
%        memory is already counted as used; this only leaves room for it to
%        grow during the run.
%
% Output:
%   nwrk: number of workers to start (always a whole number >= 1)
%   ncores: total physical cores
%   avail: available memory in GB (NaN if it could not be read)

if nargin < 1 || isempty(wmem);  wmem  = 2;    end
if nargin < 2 || isempty(cfrac); cfrac = 0.75; end
if nargin < 3 || isempty(rsv);   rsv   = 1;    end

ncores = feature('numcores');
cmax   = max(1, floor(ncores * cfrac));
avail  = availableMemoryGB;

if isnan(avail)
    nwrk = cmax;
else
    nwrk = max(1, min(cmax, floor((avail - rsv) / wmem)));
end
end

function gb = availableMemoryGB
%% availableMemoryGB: free memory in GB on Linux, macOS or Windows
gb = NaN;
try
    if ispc
        [~ , sys] = memory;
        gb = sys.PhysicalMemory.Available / 1024^3;
    elseif ismac
        [s , out] = system('vm_stat');
        if s == 0
            gb = macAvailableGB(out);
        end
    else
        txt = fileread('/proc/meminfo');
        kb  = str2double(regexp(txt, 'MemAvailable:\s+(\d+)', ...
            'tokens', 'once'));
        gb  = kb / 1024^2;
    end
catch
    gb = NaN;
end

if isempty(gb) || ~isfinite(gb); gb = NaN; end
end

function n = pagesOf(out, key, missing)
%% pagesOf: read a page count from vm_stat output [missing: value if absent]
if nargin < 3; missing = 0; end
n = str2double(regexp(out, [key ':\s+(\d+)'], 'tokens', 'once'));
if isempty(n) || isnan(n); n = missing; end
end

function gb = macAvailableGB(out)
%% macAvailableGB: memory macOS can give to new programs, like Activity Monitor
% Activity Monitor counts as used: app memory [anonymous pages that are not
% purgeable], wired memory and memory taken by the compressor. Everything
% else, including cached files, can be handed out. Falls back to counting
% free, inactive and speculative pages only if a value is missing.
psz = str2double(regexp(out, 'page size of (\d+)', 'tokens', 'once'));
fre = pagesOf(out, 'Pages free');
ina = pagesOf(out, 'Pages inactive');
spc = pagesOf(out, 'Pages speculative');
low = (fre + ina + spc) * psz / 1024^3; % cautious estimate

[~ , tot] = system('sysctl -n hw.memsize');
tot = str2double(strtrim(tot)) / 1024^3;
anm = pagesOf(out, 'Anonymous pages', NaN); % missing on old macOS
prg = pagesOf(out, 'Pages purgeable');
wrd = pagesOf(out, 'Pages wired down', NaN);
cmp = pagesOf(out, 'Pages occupied by compressor');
usd = (anm - prg + wrd + cmp) * psz / 1024^3;
gb  = tot - usd;

% Use the cautious estimate if anything could not be read or looks wrong
if ~isfinite(gb) || gb <= 0 || gb > tot
    gb = low;
else
    gb = max(gb, low);
end
end
