function set_seed(seed)
%SET_SEED  Reproducible random numbers in MATLAB (rng) and older Octave.
try
    rng(seed);
catch
    randn('state', seed); rand('state', seed);
end
end
