function exe = hqRustExe
%% hqRustExe: path to the compiled Rust tool, built first if needed
% The tool lives in rust/private/target/release. When it is missing, or the
% Rust sources changed since it was built [e.g. after git pull], it is
% rebuilt here with build_rust.m, which takes a minute.

hqdir = fileparts(fileparts(fileparts(mfilename('fullpath'))));
rdir  = fullfile(hqdir, 'rust');
exe   = fullfile(rdir, 'private', 'target', 'release', 'hq');
if ispc; exe = [exe , '.exe']; end

why = '';
if ~isfile(exe)
    why = 'is not built yet';
elseif isOutdated(rdir, exe)
    why = 'is older than its sources [HypoQuantyl was updated]';
end
if isempty(why); return; end

fprintf('\nThe Rust tool %s: building it now...\n', why);
try
    build_rust(1);
catch err
    error('hqRustExe:build', ['The Rust tool %s, and building it ' ...
        'failed:\n%s\n\nOpen build_rust.m and press Run for details, or set ' ...
        'rust = 0 and rustseg = 0 in hypoquantyl_parameters_script.m.'], ...
        why, err.message);
end
if ~isfile(exe)
    error('hqRustExe:missing', 'The Rust tool was not built:\n%s', exe);
end
end

function tf = isOutdated(rdir, exe)
%% isOutdated: any Rust source newer than the last build?
tf = false;
try
    srcs = [dir(fullfile(rdir, 'src', '**', '*.rs')) ; ...
        dir(fullfile(rdir, 'Cargo.toml')) ; dir(fullfile(rdir, 'Cargo.lock'))];
    stmp = dir(fullfile(rdir, 'private', 'build.stamp'));
    if isempty(stmp); stmp = dir(exe); end % built before stamps existed
    tf = ~isempty(srcs) && max([srcs.datenum]) > stmp.datenum + 1 / 86400;
catch
end
end
