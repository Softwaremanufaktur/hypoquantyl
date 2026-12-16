function [nwrk , ncores , avail] = hqWorkerCount(wmem, cfrac)
%% hqWorkerCount: number of parallel workers that fit in cores and free RAM
% Caps the worker count by both the CPU cores and the memory available, so
% that a parallel pool does not push the machine into swap.
%
% Usage:
%   [nwrk , ncores , avail] = hqWorkerCount(wmem, cfrac)
%
% Input:
%   wmem: estimated memory needed per worker, in GB [default 2]
%   cfrac: largest fraction of physical cores to use [default 0.75]
%
% Output:
%   nwrk: number of workers to start (always a whole number >= 1)
%   ncores: total physical cores
%   avail: free memory in GB (NaN if it could not be read)

if nargin < 1 || isempty(wmem);  wmem  = 2;    end
if nargin < 2 || isempty(cfrac); cfrac = 0.75; end

ncores = feature('numcores');
cmax   = max(1, floor(ncores * cfrac));
avail  = availableMemoryGB;

if isnan(avail)
    nwrk = cmax;
else
    % Leave the client its share of memory: it also holds the images
    nwrk = max(1, min(cmax, floor(avail / wmem) - 1));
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
            psz = str2double(regexp(out, 'page size of (\d+)', ...
                'tokens', 'once'));
            fre = pagesOf(out, 'Pages free');
            ina = pagesOf(out, 'Pages inactive');
            spc = pagesOf(out, 'Pages speculative');
            gb  = (fre + ina + spc) * psz / 1024^3;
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

function n = pagesOf(out, key)
%% pagesOf: read a page count from vm_stat output
n = str2double(regexp(out, [key ':\s+(\d+)'], 'tokens', 'once'));
if isempty(n) || isnan(n); n = 0; end
end
