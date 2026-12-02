classdef SDVA < ALGORITHM
% <2026> <multi/many> <real> <large>
% AICS_TC Optimized: JADE-Guided Convergence version

    methods
        function main(Algorithm, Problem)
            %% Parameter setting
            [qP,qE,ratioP,ratioE,ratioC,etaP,F,CR,rhoW,rhoM,rhoS,gamma,alpha,kNovel, ...
             epsP,epsE,tauP,tauE, ...
             lambdaA,lambdaU,lambdaS,tauC,epsC,etaC,rmin,rmax,dirTol,lambdaC,stallTol] = ...
                Algorithm.ParameterSet(15,15,4,4,1,0.30,0.70,0.85,0.10,0.05,0.05,0.00,2.0,5, ...
                                       0.05,0.10,0.25,0.60, ...
                                       0.8,1.0,0.6,0.45,0.08,0.50,0.01,0.15,1e-4,0.50,1e-6);
            %% Generate reference vectors
            [V,~] = UniformPoint(Problem.N, Problem.M);
            V = V ./ max(sqrt(sum(V.^2,2)), 1e-12);
            gammaVec = calcGamma(V);
            K = size(V,1);
            
            %% Initialize population, ledgers and Archive
            Population = Problem.Initialization();
            Arc = []; % 外部存档
            D = Problem.D; lower = Problem.lower; upper = Problem.upper; span = upper - lower;
            w = zeros(1,D); age = zeros(1,D);
            mP = 0; sP = 1; mE = 0; sE = 1; mC = 0; sC = 1;
            stallNiche = zeros(K,1); prevBestAPD = inf(K,1);
            
            qP = min(qP, D); qE = min(qE, D);
            successRate = [0.33, 0.33, 0.34]; 
            rhoB = 0.15; 
            gen = 0; coldPerm = randperm(D); coldPtr = 1;

            %% Optimization loop
            while Algorithm.NotTerminated(Population)
                N = Problem.N;
                age = age + 1;
                progress = Problem.FE / max(Problem.maxFE, 1);
                
                % 动态参数调整
                weights = exp(successRate / 0.15); weights = weights / sum(weights);
                NP = floor(N * weights(1));
                NE = floor(N * weights(2));
                NC = max(0, N - NP - NE);
                
                % 生境感知与 APD 计算
                rhoK = (progress^alpha) .* exp(-stallNiche / 100); 
                [assocPop, apdPop] = apdStateEx(Population.objs, V, gammaVec, alpha, progress, rhoK);
                
                % 概率分布构建
                pP = buildProbabilities(w, age, 'P', epsP, tauP);
                pE = buildProbabilities(w, age, 'E', epsE, tauE);
                [pC, uC, aC] = buildCalibrationProbabilities(w, age, lambdaU, lambdaA, tauC, epsC);
                
                OffDec = zeros(N,D); parentIdx = zeros(N,1);
                actType = repmat('P',N,1); Aset = cell(N,1); deltaX = cell(N,1);
                calVar = zeros(N,1); calUrgency = zeros(N,1);
                childCounter = 0;

                % 准备 JADE 精英池 (前 15% 个体)
                [~, rankIdx] = sort(convergenceScore(Population.objs), 'ascend');
                pBestPool = rankIdx(1:max(2, floor(0.15 * N)));

                %% --- Channel P: Progress (JADE current-to-pbest) ---
                for c = 1:NP
                    childCounter = childCounter + 1;
                    pidx = randi(N); x = Population(pidx).dec;
                    if gen == 0, [A, coldPerm, coldPtr] = coldStartSubset(coldPerm, coldPtr, D, qP);
                    else, A = weightedSampleNoReplace(pP, qP); end
                    
                    % 选择引导解与差分向量
                    pbidx = pBestPool(randi(length(pBestPool)));
                    xpbest = Population(pbidx).dec;
                    
                    r1 = randi(N); while r1 == pidx, r1 = randi(N); end
                    xr1 = Population(r1).dec;
                    
                    CombinedPool = [Population, Arc];
                    if isempty(Arc), xr2 = Population(randi(N)).dec;
                    else, r2 = randi(length(CombinedPool)); xr2 = CombinedPool(r2).dec; end
                    
                    % 变异算子
                    F1 = 0.4 + 0.4 * rand(); F2 = 0.5 * (1 - 0.5 * progress);
                    y = x;
                    y(A) = x(A) + F1 * (xpbest(A) - x(A)) + F2 * (xr1(A) - xr2(A));
                    y = min(max(y, lower), upper);
                    
                    OffDec(childCounter,:) = y; parentIdx(childCounter) = pidx;
                    actType(childCounter) = 'P'; Aset{childCounter} = A; deltaX{childCounter} = y - x;
                end

                %% --- Channel E: Expansion (DE/rand/1) ---
                for c = 1:NE
                    childCounter = childCounter + 1;
                    pidx = randi(N); x = Population(pidx).dec;
                    if gen == 0, [A, coldPerm, coldPtr] = coldStartSubset(coldPerm, coldPtr, D, qE);
                    else, A = weightedSampleNoReplace(pE, qE); end
                    idx = randperm(N, min(4, N)); idx(idx==pidx) = [];
                    if numel(idx) < 3, r1 = x; r2 = x; r3 = x;
                    else, r1 = Population(idx(1)).dec; r2 = Population(idx(2)).dec; r3 = Population(idx(3)).dec; end
                    v = x; v(A) = r1(A) + F*(r2(A)-r3(A));
                    y = x; if ~isempty(A), jrand = A(randi(numel(A))); for jj = A, if rand <= CR || jj == jrand, y(jj) = v(jj); end; end; end
                    y = min(max(y, lower), upper);
                    OffDec(childCounter,:) = y; parentIdx(childCounter) = pidx;
                    actType(childCounter) = 'E'; Aset{childCounter} = A; deltaX{childCounter} = y - x;
                end

                %% --- Channel C: Calibration (Single Dim) ---
                for c = 1:NC
                    childCounter = childCounter + 1;
                    pidx = selectCalibrationParent(assocPop, stallNiche); x = Population(pidx).dec;
                    k = assocPop(pidx); stallScalar = stallNiche(k) / (max(stallNiche) + 1e-12);
                    if gen == 0, [A, coldPerm, coldPtr] = coldStartSubset(coldPerm, coldPtr, D, 1); j = A(1); tNorm = 0.5;
                    else, j = weightedSampleNoReplace(pC, 1); j = j(1);
                        tRaw = lambdaU*uC(j) + lambdaA*aC(j) + lambdaS*stallScalar;
                        tNorm = min(max(tRaw / max(lambdaU+lambdaA+lambdaS, 1e-12), 0), 1);
                    end
                    gidx = selectGuide(pidx, assocPop, apdPop); gdec = Population(gidx).dec;
                    diffj = gdec(j) - x(j); dir = sign(diffj); if abs(diffj) < 1e-12, dir = (rand<0.5)*2-1; end
                    magRatio = min(max(etaC * tNorm, rmin), rmax); y = x; y(j) = min(max(x(j) + dir*magRatio*span(j), lower(j)), upper(j));
                    OffDec(childCounter,:) = y; parentIdx(childCounter) = pidx;
                    actType(childCounter) = 'C'; Aset{childCounter} = j; deltaX{childCounter} = y - x;
                    calVar(childCounter) = j; calUrgency(childCounter) = tNorm;
                end

                while childCounter < N
                    childCounter = childCounter + 1; pidx = randi(N); OffDec(childCounter,:) = Population(pidx).dec;
                end

                %% Evaluate and Update Archive
                Offspring = Problem.Evaluation(OffDec);
                Union = [Population, Offspring];
                [Population, selectedMask] = EnvironmentalSelectionRVEA_Ex(Union, N, V, gammaVec, alpha, progress, rhoK);
                
                % 更新存档：将本代被替换的优秀尝试存入 Archive
                replacedIdx = find(~selectedMask(1:N));
                Arc = [Arc, Population(replacedIdx)];
                if length(Arc) > N, Arc = Arc(randperm(length(Arc), N)); end
                
                surviveChild = selectedMask(N+1:end);

                %% Reward Learning
                actualSuccess = [sum(surviveChild(1:NP)), sum(surviveChild(NP+1:NP+NE)), sum(surviveChild(NP+NE+1:end))];
                counts = [NP, NE, NC];
                for cid = 1:3
                    if counts(cid) > 0, rate = actualSuccess(cid)/counts(cid); successRate(cid) = (1-rhoB)*successRate(cid) + rhoB*rate; end
                end

                [~, apdUnion] = apdStateEx(Union.objs, V, gammaVec, alpha, progress, rhoK);
                Cscore = convergenceScore(Union.objs); Nscore = noveltyScore(Union.objs, kNovel);
                
                for i = 1:N
                    pidx = parentIdx(i); A = Aset{i}; dx = deltaX{i}; act = actType(i);
                    DeltaAPD = apdUnion(pidx) - apdUnion(N + i); DeltaC = Cscore(pidx) - Cscore(N + i); DeltaN = Nscore(N + i) - Nscore(pidx);
                    rFactor = -0.2; if i <= length(surviveChild) && surviveChild(i), rFactor = 1.0; end

                    switch act
                        case 'P'
                            R = rFactor * (1.2 * tanh(DeltaAPD) + 0.8 * tanh(DeltaC));
                            [mP, sP, Rn] = updateLedgerStats(R, mP, sP, rhoM, rhoS);
                            w = updateW(w, A, dx, span, Rn, rhoW);
                        case 'E'
                            R = rFactor * (tanh(DeltaN) + 0.5 * tanh(DeltaAPD));
                            [mE, sE, Rn] = updateLedgerStats(R, mE, sE, rhoM, rhoS);
                            w = updateW(w, A, dx, span, Rn, rhoW);
                        case 'C'
                            j = calVar(i); R = rFactor * (tanh(DeltaAPD) - lambdaC * tanh(max(0, -DeltaC)));
                            [mC, sC, Rn] = updateLedgerStats(R, mC, sC, rhoM, rhoS);
                            w(j) = (1-rhoW)*w(j) + rhoW*Rn;
                    end
                    if ~isempty(A), age(A) = 0; end
                end
                if mod(gen, 20) == 0, lowIdx = w < quantile(w, 0.05); w(lowIdx) = w(lowIdx) + rand(1, sum(lowIdx)) * 0.05; end
                w = w * 0.99 + 0.005;

                % 生境停滞更新
                [assocNew, apdNew] = apdStateEx(Population.objs, V, gammaVec, alpha, progress, rhoK);
                for k = 1:K
                    idxk = find(assocNew == k);
                    if ~isempty(idxk)
                        curB = min(apdNew(idxk));
                        if isfinite(prevBestAPD(k)) && curB < prevBestAPD(k) - stallTol, stallNiche(k) = 0;
                        else, stallNiche(k) = stallNiche(k) + 1; end
                        prevBestAPD(k) = curB;
                    else, stallNiche(k) = stallNiche(k) + 1; end
                end
                gen = gen + 1;
            end
        end
    end
end

%% --- 辅助函数 ---
function gammaVec = calcGamma(V)
    cosine = max(min(V*V', 1), -1);
    angleM = acos(cosine); angleM(logical(eye(size(angleM,1)))) = inf;
    gammaVec = min(angleM, [], 2); gammaVec(~isfinite(gammaVec)) = pi/2;
end

function [assoc, apd] = apdStateEx(Obj, V, gammaVec, alpha, progress, rhoK)
    Zmin = min(Obj, [], 1); Y = Obj - Zmin; d = sqrt(sum(Y.^2, 2)) + 1e-12; Yn = Y ./ d;
    cosine = max(min(Yn * V', 1), -1); [maxc, assoc] = max(cosine, [], 2);
    theta = acos(maxc); if length(rhoK) > 1, currRho = rhoK(assoc); else, currRho = progress^alpha; end
    g = max(gammaVec(assoc), 1e-12); apd = d .* (1 + size(Obj, 2) * currRho .* theta ./ g);
end

function [Next, mask] = EnvironmentalSelectionRVEA_Ex(Pop, N, V, gammaVec, alpha, progress, rhoK)
    [assoc, apd] = apdStateEx(Pop.objs, V, gammaVec, alpha, progress, rhoK);
    mask = false(1, numel(Pop));
    for k = 1:size(V, 1)
        idx = find(assoc == k); if ~isempty(idx), [~, b] = min(apd(idx)); mask(idx(b)) = true; end
    end
    sel = find(mask);
    if numel(sel) > N, [~, ord] = sort(apd(sel), 'ascend'); mask(sel(ord(N+1:end))) = false;
    elseif numel(sel) < N, rem = find(~mask); [~, ord] = sort(apd(rem), 'ascend'); mask(rem(ord(1:min(N-numel(sel), numel(rem))))) = true; end
    Next = Pop(mask);
end

function [A, perm, ptr] = coldStartSubset(perm, ptr, D, q)
    if ptr + q - 1 > D, perm = randperm(D); ptr = 1; end
    q_actual = min(q, D); A = perm(ptr : ptr + q_actual - 1); ptr = ptr + q_actual;
end

function p = buildProbabilities(w, age, action, epsA, tauA)
    rw = rankNormalize(w); ra = rankNormalize(age);
    if strcmp(action, 'P'), s = 1.0*rw + 0.2*ra; else, s = 0.7*rw + 0.6*ra; end
    z = (s - max(s)) / max(tauA, 1e-12); ex = exp(z); ps = ex / sum(ex); p = (1-epsA)*ps + epsA/numel(w);
end

function [p, u, ra] = buildCalibrationProbabilities(w, age, lambdaU, lambdaA, tauC, epsC)
    rw = rankNormalize(w); ra = rankNormalize(age);
    u = 1 - 2*abs(rw - 0.5); s = lambdaU*u + lambdaA*ra;
    z = (s - max(s)) / max(tauC, 1e-12); ex = exp(z); ps = ex / sum(ex); p = (1-epsC)*ps + epsC/numel(w);
end

function r = rankNormalize(x)
    [~, ord] = sort(x, 'ascend'); n = numel(x); r = zeros(size(x));
    if n > 1, r(ord) = (0:n-1)/(n-1); else, r(:) = 0.5; end
end

function A = weightedSampleNoReplace(p, q)
    D = numel(p); q_eff = min(q, D);
    score = log(p + 1e-12) - log(-log(rand(1, D) + 1e-12)); [~, idx] = sort(score, 'descend'); A = idx(1:q_eff);
end

function idxG = selectGuide(idxP, assoc, apd)
    same = find(assoc == assoc(idxP));
    if numel(same) > 1
        [~, b] = min(apd(same)); idxG = same(b);
        if idxG == idxP, same(same==idxP) = []; [~, b] = min(apd(same)); idxG = same(b); end
    else, [~, idxG] = min(apd); end
end

function pidx = selectCalibrationParent(assoc, stallNiche)
    st = stallNiche(assoc); w = 0.3 + 0.7 * (st / (max(st) + 1e-12));
    c = cumsum(w / sum(w)); pidx = find(rand <= c, 1, 'first');
    if isempty(pidx), pidx = randi(numel(assoc)); end
end

function [m, s, Rn] = updateLedgerStats(R, m, s, rhoM, rhoS)
    m = (1-rhoM)*m + rhoM*R; s = (1-rhoS)*s + rhoS*abs(R - m);
    Rn = min(max((R - m)/(s + 1e-12), -1), 1);
end

function w = updateW(w, A, dx, span, Rn, rhoW)
    if isempty(A), return; end
    raw = abs(dx(A)) ./ (span(A) + 1e-12);
    omega = 0.5*(1/numel(A)) + 0.5*(raw / (sum(raw) + 1e-12));
    for k = 1:numel(A), j = A(k); w(j) = (1-rhoW)*w(j) + rhoW*omega(k)*Rn; end
end

function C = convergenceScore(Obj)
    mi = min(Obj,[],1); ma = max(Obj,[],1);
    NObj = (Obj - mi) ./ max(ma - mi, 1e-12); C = sqrt(sum(NObj.^2, 2));
end

function N = noveltyScore(Obj, k)
    n = size(Obj, 1); mi = min(Obj,[],1); ma = max(Obj,[],1);
    NObj = (Obj - mi) ./ max(ma - mi, 1e-12);
    D = pdist2(NObj, NObj); D(logical(eye(n))) = inf;
    kk = min(k, n-1); sorted = sort(D, 2);
    if kk > 0, N = mean(sorted(:, 1:kk), 2); else, N = zeros(n, 1); end
end
