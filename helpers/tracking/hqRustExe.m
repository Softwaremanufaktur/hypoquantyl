function exe = hqRustExe
%% hqRustExe: path to the compiled Rust tool, with help if it is missing
% The tool is built by build_rust.m into rust/private/target/release.

hqdir = fileparts(fileparts(fileparts(mfilename('fullpath'))));
exe   = fullfile(hqdir, 'rust', 'private', 'target', 'release', 'hq');
if ispc; exe = [exe , '.exe']; end

if ~isfile(exe)
    error('hqRustExe:missing', ['The Rust tool is not built yet:\n%s\n\n' ...
        'Open build_rust.m in the HypoQuantyl folder and press Run, or set ' ...
        'rust = 0 in hypoquantyl_parameters_script.m to track in MATLAB.'], exe);
end
end
