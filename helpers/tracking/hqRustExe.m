function exe = hqRustExe
%% hqRustExe: path to the compiled Rust tool, with help if it is missing
% The tool is built by build_rust.m into rust/private/target/release. It is
% not rebuilt when HypoQuantyl is updated, so this also stops with a clear
% message when the Rust sources are newer than the tool.

hqdir = fileparts(fileparts(fileparts(mfilename('fullpath'))));
exe   = fullfile(hqdir, 'rust', 'private', 'target', 'release', 'hq');
if ispc; exe = [exe , '.exe']; end

if ~isfile(exe)
    error('hqRustExe:missing', ['The Rust tool is not built yet:\n%s\n\n' ...
        'Open build_rust.m in the HypoQuantyl folder and press Run, or set ' ...
        'rust = 0 and rustseg = 0 in hypoquantyl_parameters_script.m.'], exe);
end

% Sources changed since the last build [e.g. after git pull]?
try
    rdir = fullfile(hqdir, 'rust');
    srcs = [dir(fullfile(rdir, 'src', '**', '*.rs')) ; ...
        dir(fullfile(rdir, 'Cargo.toml')) ; dir(fullfile(rdir, 'Cargo.lock'))];
    bin  = dir(exe);
    if ~isempty(srcs) && max([srcs.datenum]) > bin.datenum + 1 / 86400
        error('hqRustExe:outdated', ['The Rust tool is older than its ' ...
            'sources [HypoQuantyl was updated since it was built].\n\n' ...
            'Open build_rust.m in the HypoQuantyl folder and press Run, ' ...
            'then start again.']);
    end
catch err
    if strcmp(err.identifier, 'hqRustExe:outdated'); rethrow(err); end
end
end
