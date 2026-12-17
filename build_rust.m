function exe = build_rust(quiet)
%% build_rust: one-click build of HypoQuantyl's Rust tool
% Open this file in MATLAB and press the green Run button.
%
% HypoQuantyl also runs this by itself [quietly] when rust = 1 or
% rustseg = 1 and the tool is missing or older than its sources, e.g.
% after git pull.
%
% Input:
%   quiet: no dialogs; errors are thrown instead of shown [default 0]
%
% Builds rust/private/target/release/hq [hq.exe on Windows], the compiled
% tracking tool used when rust = 1 in hypoquantyl_parameters_script.m. It
% needs the free Rust compiler, installed once from https://rustup.rs. This
% script explains how if it is missing.
%
% Building changes nothing outside the HypoQuantyl folder. To undo it,
% delete the folder rust/private.

if nargin < 1; quiet = 0; end
ttl = 'Build Rust tool';
exe = '';
try
    hqdir = fileparts(mfilename('fullpath'));
    if isempty(hqdir); hqdir = pwd; end
    rdir  = fullfile(hqdir, 'rust');

    %% 1) Find cargo [Rust's build tool]
    cargo = findCargo;
    if isempty(cargo)
        if ispc
            how = {'The Rust compiler is not installed. To install it:', '', ...
                '1. Go to  https://rustup.rs  and download rustup-init.exe', ...
                '2. Run it and accept the defaults. If it asks for the', ...
                '   Visual Studio C++ Build Tools, let it install them', ...
                '3. Restart MATLAB and run build_rust.m again'};
        else
            how = {'The Rust compiler is not installed. To install it:', '', ...
                '1. Open the Terminal app', ...
                '2. Paste this line and press Enter:', ...
                '   curl --proto ''=https'' --tlsv1.2 -sSf https://sh.rustup.rs | sh', ...
                '3. Press Enter again to accept the defaults', ...
                '4. Run build_rust.m again'};
            if ismac
                how = [how , {'', ['If it complains about missing developer ' ...
                    'tools, first run:  xcode-select --install']}];
            end
        end
        if quiet
            error('buildrust:nocargo', '%s\n', how{:});
        end
        fprintf('%s\n', how{:});
        uiwait(msgbox(how, ttl, 'modal'));
        return;
    end
    fprintf('Using %s\n', cargo);

    %% 2) Build
    fprintf('Building the Rust tool [the first build takes a few minutes]...\n');
    % MATLAB points programs it starts at its own libraries; clear that so
    % cargo uses the system's
    cmd = sprintf(['cd "%s" && env -u LD_LIBRARY_PATH -u DYLD_LIBRARY_PATH ' ...
        '"%s" build --release'], rdir, cargo);
    if ispc; cmd = sprintf('cd /d "%s" && "%s" build --release', rdir, cargo); end
    st = system(cmd, '-echo');
    if st ~= 0
        error('buildrust:build', 'Building stopped with an error [see the Command Window].');
    end

    %% 3) Check it runs
    exe = hqRustExeIn(hqdir);
    [st , out] = system(winQuote(sprintf('"%s" --version', exe)));
    if st ~= 0
        error('buildrust:run', 'The tool was built but does not run:\n%s', out);
    end

    % Mark the build as current [see hqRustExe]
    fid = fopen(fullfile(rdir, 'private', 'build.stamp'), 'w');
    if fid > 0; fprintf(fid, '%s\n', datestr(now, 31)); fclose(fid); end

    msg = sprintf(['Done! %s\n%s\n\nTo use it, set  rust = 1  in ' ...
        'hypoquantyl_parameters_script.m.'], strtrim(out), exe);
    fprintf('%s\n', msg);
    if ~quiet; uiwait(msgbox(msg, ttl, 'modal')); end

catch err
    if quiet; rethrow(err); end
    fprintf(2, '%s\n', err.getReport);
    uiwait(errordlg({'Building stopped with an error:', '', err.message, ...
        '', 'Details are in the Command Window.'}, ttl, 'modal'));
end
end

function cargo = findCargo
%% findCargo: cargo on the PATH, or where rustup installs it
% MATLAB on macOS does not see the Terminal's PATH, so look in ~/.cargo too.
cargo = '';
if ispc
    home = getenv('USERPROFILE');
    cand = {fullfile(home, '.cargo', 'bin', 'cargo.exe'), 'cargo'};
else
    home = getenv('HOME');
    cand = {fullfile(home, '.cargo', 'bin', 'cargo'), 'cargo'};
end
for i = 1 : numel(cand)
    [st , ~] = system(winQuote(sprintf('"%s" --version', cand{i})));
    if st == 0
        cargo = cand{i};
        return;
    end
end
end

function exe = hqRustExeIn(hqdir)
%% hqRustExeIn: where the build puts the tool
exe = fullfile(hqdir, 'rust', 'private', 'target', 'release', 'hq');
if ispc; exe = [exe , '.exe']; end
end

function cmd = winQuote(cmd)
%% winQuote: cmd.exe strips one pair of quotes from a command starting with one
if ispc; cmd = ['"' , cmd , '"']; end
end
