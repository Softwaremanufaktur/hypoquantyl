function compile_mex
%% compile_mex: one-click build of the fast interpolation helper
% Open this file in MATLAB and press the green Run button.
%
% Tracking samples images with ba_interp2. Its fast compiled version ships for
% Linux and Intel Macs only. On other computers (Apple Silicon Macs, Windows)
% MATLAB's much slower interp2 is used instead, which also handles image
% borders slightly differently. This script:
%   1. Checks whether a working fast version is already there
%   2. Checks for a C++ compiler, and explains how to install one if missing
%   3. Builds helpers/compiled/ba_interp2_c.<mexext> and tests it
%
% Share the built file (for example, commit it to the repository) so others
% with the same kind of computer do not need to compile it.
%
% The MATLAB search path is put back as it was when this finishes, so
% HypoQuantyl's functions cannot get in the way of other projects.

% Put the search path back as it was when this function ends, however it ends
oldpath = path;
rst     = onCleanup(@() path(oldpath)); %#ok<NASGU>

try
    %% Add HypoQuantyl to the MATLAB path [without the .git folder]
    hqdir = fileparts(mfilename('fullpath'));
    if isempty(hqdir); hqdir = pwd; end
    hqpth = strsplit(genpath(hqdir), pathsep);
    hqpth = hqpth(~cellfun(@isempty, hqpth) & ...
        ~contains(hqpth, [filesep '.git']));
    addpath(strjoin(hqpth, pathsep));

    cdir = fullfile(hqdir, 'helpers', 'compiled');
    src  = fullfile(cdir, 'ba_interp2.cpp');
    ext  = mexext;
    out  = fullfile(cdir, ['ba_interp2_c.' ext]);
    ttl  = 'Compile fast helper';
    fprintf('Computer type: %s [%s]\n', computer, ext);

    % Known answer: interpolating at pixel centres returns the pixel values
    F     = magic(7);
    [X,Y] = meshgrid(2 : 6, 2 : 6);
    works = @(fn) isequal(fn(F, X, Y), F(2 : 6, 2 : 6));

    %% 1) Already there and working?
    if exist('ba_interp2_c', 'file') == 3 && tryFast(@ba_interp2_c, works)
        msg = sprintf(['The fast version is already there and works:\n%s' ...
            '\n\nNothing to do.'], which('ba_interp2_c'));
        fprintf('%s\n', msg);
        uiwait(msgbox(msg, ttl, 'modal'));
        return;
    end

    if exist('ba_interp2', 'file') == 3
        % Older builds were named ba_interp2 itself [e.g. on Intel Macs]
        if tryFast(@ba_interp2, works)
            msg = sprintf(['The fast version is already there and works:\n' ...
                '%s\n\nNothing to do.'], which('ba_interp2'));
            fprintf('%s\n', msg);
            uiwait(msgbox(msg, ttl, 'modal'));
            return;
        end
        error('compilemex:broken', ['%s is there but does not work on ' ...
            'this computer. Move it out of the folder and run this again.'], ...
            which('ba_interp2'));
    end

    %% 2) Is a C++ compiler set up?
    cc = mex.getCompilerConfigurations('C++', 'Selected');
    didSetup = false;
    if isempty(cc)
        % Picks the compiler by itself if exactly one is installed
        try mex('-setup', 'C++'); catch; end
        cc       = mex.getCompilerConfigurations('C++', 'Selected');
        didSetup = ~isempty(cc);
    end

    if isempty(cc)
        if ismac
            how = {'Apple''s free compiler tools are missing. To install them:', ...
                '', '1. Open the Terminal app (in Applications > Utilities)', ...
                '2. Type:  xcode-select --install   and press Enter', ...
                '3. Click Install and wait until it finishes', ...
                '4. Run compile_mex.m again'};
        elseif ispc
            how = {'MATLAB needs a free C++ compiler. To install it:', ...
                '', '1. In MATLAB, open Add-Ons (Home tab)', ...
                '2. Search for:  MinGW-w64', ...
                '3. Install "MATLAB Support for MinGW-w64 C/C++ Compiler"', ...
                '4. Run compile_mex.m again'};
        else
            how = {'No C++ compiler found. Install g++ with your package', ...
                'manager (for example:  sudo apt install g++),', ...
                'then run compile_mex.m again.'};
        end
        fprintf('%s\n', how{:});
        uiwait(msgbox(how, ttl, 'modal'));
        return;
    end
    fprintf('Using compiler: %s\n', cc.Name);
    if didSetup
        fprintf(['Selected %s as MATLAB''s C++ compiler. This is saved in ' ...
            'MATLAB''s settings; the README explains how to undo it.\n'], ...
            cc.Name);
    end

    %% 3) Build and test
    fprintf('Compiling %s ...\n', src);
    mex('-O', src, '-output', 'ba_interp2_c', '-outdir', cdir);
    rehash;
    clear ba_interp2 ba_interp2_c; % forget the earlier "not compiled" check

    if ~tryFast(@ba_interp2_c, works)
        error('compilemex:test', ['%s was built but gave wrong results ' ...
            'in a quick test. Please report this.'], out);
    end

    msg = sprintf(['Done! The fast helper was built and tested:\n%s\n\n' ...
        'Tip: share this file (for example, commit it to the repository) ' ...
        'so others with the same kind of computer do not need to ' ...
        'compile it.'], out);
    fprintf('%s\n', msg);
    uiwait(msgbox(msg, ttl, 'modal'));

catch err
    fprintf(2, '%s\n', err.getReport);
    uiwait(errordlg({'Compiling stopped with an error:', '', err.message, ...
        '', 'Details are in the Command Window.'}, 'Compile fast helper', ...
        'modal'));
end
end

function ok = tryFast(fn, works)
%% tryFast: true if the compiled function runs and gives the known answer
try
    ok = works(fn);
catch
    ok = false;
end
end
