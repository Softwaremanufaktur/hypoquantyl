function R = hqReadResults(fin)
%% hqReadResults: read the results.json and results.bin that hq run writes
%
% Usage:
%   R = hqReadResults(fin)
%
% Input:
%   fin: results.json, or the folder that holds it [one genotype's output]
%
% Output:
%   R: the contents of results.json, with every array in place
%
% Example:
%   R = hqReadResults('hq_output/230220_dark_cry1');
%   imagesc(R.stats.velocity);                  % mm / h
%   m = R.seedlings(1).midlines(:,:,5);         % midline of frame 5 [50 x 2]
%
% The same velocity and REGR tables are in velocity.csv and regr.csv:
%   V = readmatrix(fullfile(dout, 'velocity.csv'));  % row 1: hours; column 1: mm

if isfolder(fin); fin = fullfile(fin, 'results.json'); end
R   = jsondecode(fileread(fin));
fid = fopen(fullfile(fileparts(fin), R.data_file), 'r', 'ieee-le');
if fid < 0
    error('hqReadResults:bin', 'Could not open %s next to %s', R.data_file, fin);
end
B = fread(fid, inf, 'float64=>double');
fclose(fid);
R = fill(R, B);
end

function v = fill(v, B)
% Replace every {type: 'mat', size, offset} with its numbers
if isstruct(v)
    if isscalar(v) && isfield(v, 'type') && isequal(v.type, 'mat') && isfield(v, 'offset')
        sz = reshape(v.size, 1, []);
        n  = prod(sz);
        v  = reshape(B(v.offset + (1 : n)), [sz , ones(1, 2 - numel(sz))]);
        return;
    end
    for i = 1 : numel(v)
        for fn = fieldnames(v)'
            v(i).(fn{1}) = fill(v(i).(fn{1}), B);
        end
    end
elseif iscell(v)
    v = cellfun(@(x) fill(x, B), v, 'UniformOutput', false);
end
end
