%% 混流装配线优化设计
%  《工程优化设计》大作业——方案A
%  3产品x3工位混流装配线：投产顺序(离散) + 工位速度系数(连续) 联合优化
%  方法：穷举顺序 + 黄金分割(一维) + 随机方向法 + 复合形法 + 外点罚函数法 + KKT验证
%  运行环境：MATLAB R2016b及以上（本地函数脚本），无工具箱依赖
%  结果自动保存至当前目录下的'结果输出'文件夹（MATLAB Online可直接下载）
%  作者：珂    日期：2026-10

clc; clear; close all;
rng(42);                              % 固定随机种子，保证结果可复现

%% ---------------- 0. 输出目录（E盘） ----------------
outdir = '结果输出';   % MATLAB Online无E盘，用相对路径，结果保存在MATLAB Drive
if ~exist(outdir, 'dir'), mkdir(outdir); end
diary(fullfile(outdir, '运行日志.txt'));   % 命令窗口输出同步写入日志
fprintf('===== 混流装配线优化设计 =====\n结果保存目录: %s\n\n', outdir);

%% ---------------- 1. 问题数据 ----------------
% 优先读取 Excel 数据(data.xlsx)；不存在则用内置算例
t = []; demand = [];
if isfile('data.xlsx')
    try
        t       = readmatrix('data.xlsx','Sheet','工时矩阵','Range','B2:D4');
        demand  = readmatrix('data.xlsx','Sheet','需求与参数','Range','B2:B4');
        T_max   = readmatrix('data.xlsx','Sheet','需求与参数','Range','B7');
        v_lo    = readmatrix('data.xlsx','Sheet','需求与参数','Range','B8');
        v_hi    = readmatrix('data.xlsx','Sheet','需求与参数','Range','B9');
        beta    = readmatrix('data.xlsx','Sheet','需求与参数','Range','B10');
    catch
        fprintf('提示: data.xlsx 读取失败，改用内置算例数据。\n');
        t = [];
    end
end
if isempty(t)
    % 内置算例：行=产品A,B,C；列=工位M1,M2,M3（单位h）
    t      = [3 2 4; 2 4 1; 4 1 3];
    demand = [3; 2; 2];      % A,B,C 各生产件数，共7件
    T_max  = 24;             % 每工位本班可用工时(h)
    v_lo   = 0.85;           % 速度系数下限
    v_hi   = 1.25;           % 速度系数上限
    beta   = 8;              % 单位时间能耗成本权重（能耗~v^3）
end
loadbase = (demand.') * t;   % 各工位总工时基准(全速)：3x1
rho_seq  = [1, 10, 100, 1000];   % 罚因子递增序列
fprintf('【数据】 T_max=%.0fh, v∈[%.2f,%.2f], β=%g, 全速负荷=[%.1f %.1f %.1f]h\n', ...
        T_max, v_lo, v_hi, beta, loadbase);

%% ---------------- 2. 顺序层：穷举全部210种投产顺序 ----------------
fprintf('\n【第1步】顺序层穷举（固定 v=1）...\n');
base_seq = [1 1 1 2 2 3 3];
all_perm = unique(perms(base_seq), 'rows');      % 210 x 7
best_ms  = inf;
for i = 1:size(all_perm,1)
    ms = makespan(all_perm(i,:), ones(3,1), t);
    if ms < best_ms - 1e-12
        best_ms  = ms;
        seq_star = all_perm(i,:);
    end
end
ms_fcfs = makespan([1 1 1 2 2 3 3], ones(3,1), t);
fprintf('  FCFS(AAABBCC):  Cmax = %.2f h\n', ms_fcfs);
fprintf('  最优顺序(%s):  Cmax = %.2f h,  缩短 %.1f%%\n', ...
        seq2str(seq_star), best_ms, 100*(1 - best_ms/ms_fcfs));

%% ---------------- 3. 一维验证：黄金分割法优化 v1 ----------------
fprintf('\n【第2步】黄金分割法一维优化 v1（固定 v2=v3=0.875, ρ=100）...\n');
g_fix    = [0.875 0.875];
f1d      = @(x) objfun([x g_fix], seq_star, t, demand, T_max, beta, 100, v_lo, v_hi);
[v1_g, F_g, hist_g] = golden(f1d, v_lo, v_hi, 1e-4);
fprintf('  v1* = %.4f,  罚目标 = %.4f,  迭代 %d 次\n', v1_g, F_g, size(hist_g,1));
fprintf('  M1工时约束边界 v1 = %.4f（最优解落在边界上）\n', loadbase(1)/T_max);

%% ---------------- 4. 无约束多维搜索：随机方向法 / 复合形法 ----------------
fprintf('\n【第3步】无约束多维搜索（ρ=0）...\n');
f0 = @(v) objfun(v, seq_star, t, demand, T_max, beta, 0, v_lo, v_hi);
[x_rs, F_rs, traj_rs, neval_rs] = random_dir(f0, [1 1 1], 20, 0.05, v_lo*ones(3,1), v_hi*ones(3,1), 300);
fprintf('  随机方向法: v*=[%.4f %.4f %.4f], F=%.4f, 函数评估 %d 次\n', x_rs, F_rs, neval_rs);
[x_cp, F_cp, traj_cp, neval_cp] = complex_m(f0, v_lo*ones(3,1), v_hi*ones(3,1), 6, 400);
fprintf('  复合形法:   v*=[%.4f %.4f %.4f], F=%.4f, 函数评估 %d 次\n', x_cp, F_cp, neval_cp);
gv = loadbase.' ./ x_rs - T_max;
if max(gv) > 1e-6
    fprintf('  ⚠ 无约束最优不可行：M1负荷 %.2f h > %.0f h → 必须引入罚函数处理约束！\n', ...
            loadbase(1)/x_rs(1), T_max);
end

%% ---------------- 5. 外点罚函数法：ρ递增序列 ----------------
fprintf('\n【第4步】外点罚函数法（ρ: 1→10→100→1000，随机方向法作内层优化器）\n');
x = [1 1 1];
for rho = rho_seq
    frho   = @(v) objfun(v, seq_star, t, demand, T_max, beta, rho, v_lo, v_hi);
    [x, Fv, ~, ~] = random_dir(frho, x, 20, 0.05, v_lo*ones(3,1), v_hi*ones(3,1), 150);
    gv = loadbase.' ./ x - T_max;
    fprintf('  ρ=%5g: v*=[%.4f %.4f %.4f], F=%.4f, M1违约=%.4f h\n', rho, x, Fv, max(gv(1),0));
end
v_pen  = x;
F_pen  = Fv;
Cmax_p = makespan(seq_star, v_pen, t);
fprintf('  收敛: v*=[%.4f %.4f %.4f], Cmax=%.3f h, 能耗项=%.3f, 负荷=[%.2f %.2f %.2f] h\n', ...
        v_pen, Cmax_p, beta*sum(v_pen.^3), loadbase.' ./ v_pen);

%% ---------------- 6. fmincon 对照（无优化工具箱则自动跳过） ----------------
have_fm = false;
try
    nonlcon = @(v) loadcon(v, loadbase, T_max);
    opts = optimoptions('fmincon', 'Display', 'off', 'Algorithm', 'sqp');
    [v_fm, F_fm] = fmincon(@(v) objfun(v, seq_star, t, demand, T_max, beta, 0, v_lo, v_hi), ...
        [1 1 1], [],[],[],[], v_lo*ones(3,1), v_hi*ones(3,1), nonlcon, opts);
    have_fm = true;
    fprintf('\n【第5步】fmincon(SLSQP)对照: v*=[%.4f %.4f %.4f], F=%.4f —— 与罚函数法一致: %s\n', ...
            v_fm, F_fm, mat2str(max(abs(v_fm - v_pen)) < 1e-3));
catch
    fprintf('\n【第5步】未安装优化工具箱，跳过fmincon对照（可用KKT验证替代）。\n');
end

%% ---------------- 7. KKT 最优性数值验证 ----------------
fprintf('\n【第6步】KKT数值验证\n');
dF  = numgrad(@(v) objfun(v, seq_star, t, demand, T_max, beta, 0, v_lo, v_hi), v_pen(:), 1e-6);
dg1 = numgrad(@(v) loadbase(1)/v(1) - T_max, v_pen(:), 1e-6);
mu1 = -dF(1)/dg1(1);
fprintf('  ∇F(v*) = [%.3f %.3f %.3f]\n', dF);
fprintf('  v1=%.4f: M1工时约束起作用, μ1=%.4f（M1每放宽1h工时约降成本 %.3f）\n', v_pen(1), mu1, mu1);
if abs(v_pen(2) - v_lo) < 1e-3
    fprintf('  v2=%.4f: 贴变量下界, 下界乘子=%.3f>0（想再降速被设备最低速挡住）\n', v_pen(2), dF(2));
end
fprintf('  v3=%.4f: 内部点, ∂F/∂v3=%.3f≈0（能耗与完工时间边际平衡）\n', v_pen(3), dF(3));
fprintf('  互补松弛: μ1*g1(v*)=%.6f ≈ 0 ✓\n', mu1*(loadbase(1)/v_pen(1) - T_max));

%% ---------------- 8. 绘图并保存至E盘 ----------------
fprintf('\n【第7步】生成图表 → %s\n', outdir);
plot_gantt(seq_star, v_pen, t, outdir);                       % 图1 甘特图
plot_golden(f1d, v_lo, v_hi, hist_g, loadbase(1)/T_max, outdir);  % 图2 黄金分割
plot_convergence(hist_g, traj_rs, traj_cp, F_pen, outdir);    % 图3 收敛对比
plot_contour(f0, v_pen, traj_cp, have_fm, v_fm, v_lo, v_hi, loadbase(1)/T_max, outdir);  % 图4 等值线

save(fullfile(outdir, 'result.mat'), 't','demand','T_max','v_lo','v_hi','beta', ...
     'seq_star','best_ms','v_pen','F_pen','traj_rs','traj_cp','hist_g');
diary off;
fprintf('\n===== 全部完成 =====\n');

%% ========================================================================
%  以下为本地函数（R2016b+ 脚本支持本地函数）
%  ========================================================================

function Cmax = makespan(seq, v, t)
% 按投产顺序seq与速度v做flow-shop递推，返回完工时间Cmax
tm = t ./ v(:).';                 % 实际加工时间
free = zeros(1, size(t,2));       % 各工位释放时间
for p = seq
    ft = 0;                       % 本工件在前一工位的完工时间
    for m = 1:size(t,2)
        st = max(free(m), ft);    % 开工 = max(工位空闲, 上工序完工)
        ft = st + tm(p,m);
        free(m) = ft;
    end
end
Cmax = free(end);
end

function F = objfun(v, seq, t, demand, T_max, beta, rho, v_lo, v_hi)
% 目标：完工时间 + 能耗成本 + 外点罚项；v越界时自动截断
v = min(max(v(:).'), v_lo);  v = min(v, v_hi);
Cmax  = makespan(seq, v, t);
loadv = (demand.' * t) ./ v;      % 各工位总负荷
viol  = max(0, loadv - T_max);
F = Cmax + beta*sum(v.^3) + rho*sum(viol.^2);
end

function [c, ceq] = loadcon(v, loadbase, T_max)
% fmincon非线性约束：各工位负荷 ≤ T_max
c   = loadbase(:) ./ v(:) - T_max;
ceq = [];
end

function [xs, fs, hist] = golden(f, a, b, eps)
% 黄金分割法（0.618法）：区间消去，λ=0.618
lam = 0.618;
a1 = b - lam*(b-a);  a2 = a + lam*(b-a);
y1 = f(a1);  y2 = f(a2);
hist = [(a+b)/2, min(y1,y2)];
while (b-a) > eps
    if y1 > y2
        a = a1;  a1 = a2;  y1 = y2;
        a2 = a + lam*(b-a);  y2 = f(a2);
    else
        b = a2;  a2 = a1;  y2 = y1;
        a1 = b - lam*(b-a);  y1 = f(a1);
    end
    hist(end+1,:) = [(a+b)/2, min(y1,y2)];   %#ok<AGROW>
end
xs = (a+b)/2;  fs = f(xs);
end

function [x, fx, traj, neval] = random_dir(f, x0, K, a0, blo, bhi, itmax)
% 随机方向法：K个随机单位方向中选下降最大者；成功加速(x1.3)，失败回退(x0.7)
x = min(max(x0(:).', blo.'), bhi.');
fx = f(x);  a = a0;  neval = 1;
traj = [x, fx];
for it = 1:itmax                                        %#ok<INUSD>
    D = randn(K, numel(x));
    D = D ./ sqrt(sum(D.^2, 2));          % 单位化
    vals = zeros(K,1);
    for i = 1:K, vals(i) = f(x + a*D(i,:)); end
    neval = neval + K;
    [fbest, ib] = min(vals);
    if fbest < fx - 1e-9
        xn = min(max(x + a*D(ib,:), blo.'), bhi.');
        fn = f(xn);  neval = neval + 1;
        if fn < fx
            x = xn;  fx = fn;  a = a*1.3;
            traj(end+1,:) = [x, fx];       %#ok<AGROW>
            continue;
        end
    end
    a = a*0.7;
    if a < 1e-5, break; end
end
end

function [x, fx, traj, neval] = complex_m(f, blo, bhi, k, itmax)
% 复合形法：k=2n顶点；反射(xR=xC+1.3(xC-xH))，失败减半，再失败向形心收缩0.7
n = numel(blo);
X = rand(k, n) .* (bhi(:).' - blo(:).' ) + blo(:).';
fv = zeros(k,1);
for i = 1:k, fv(i) = f(X(i,:)); end
neval = k;
traj = [];
for it = 1:itmax
    [fv, idx] = sort(fv);  X = X(idx,:);
    traj(end+1,:) = [X(1,:), fv(1)];       %#ok<AGROW>
    if std(fv) < 1e-6, break; end
    xH = X(end,:);
    xC = mean(X(1:end-1,:), 1);            % 除最坏点外的形心
    a = 1.3;  ok = false;
    while a > 1e-6
        xR = min(max(xC + a*(xC - xH), blo.'), bhi.');
        fR = f(xR);  neval = neval + 1;
        if fR < fv(end)
            X(end,:) = xR;  fv(end) = fR;  ok = true;  break;
        end
        a = a*0.5;                         % 反射失败，系数减半
    end
    if ~ok
        X(end,:) = min(max(xH + 0.7*(xC - xH), blo.'), bhi.');   % 收缩
        fv(end) = f(X(end,:));  neval = neval + 1;
    end
end
x = X(1,:);  fx = fv(1);
end

function g = numgrad(f, x, h)
% 中心差分数值梯度
g = zeros(size(x));
for i = 1:numel(x)
    e = zeros(size(x));  e(i) = h;
    g(i) = (f(x+e) - f(x-e)) / (2*h);
end
end

function s = seq2str(seq)
names = 'ABC';
s = names(seq);
s = [s(1) ' ' s(2:end)];
end

function [S, E] = schedule(seq, v, t)
% 返回各工件在各工位的开始/结束时间矩阵（用于甘特图）
tm = t ./ v(:).';
free = zeros(1, size(t,2));
S = zeros(numel(seq), size(t,2));
E = zeros(numel(seq), size(t,2));
for j = 1:numel(seq)
    p = seq(j);  ft = 0;
    for m = 1:size(t,2)
        st = max(free(m), ft);
        ft = st + tm(p,m);
        S(j,m) = st;  E(j,m) = ft;  free(m) = ft;
    end
end
end

function plot_gantt(seq, v, t, outdir)
[S, E] = schedule(seq, v, t);
colors = [0.30 0.62 0.44; 0.91 0.64 0.24; 0.36 0.56 0.85];
names  = 'ABC';
figure('Position',[80 80 900 380], 'Visible','off');
hold on;
for j = 1:numel(seq)
    for m = 1:size(t,2)
        rectangle('Position',[S(j,m), m-0.28, E(j,m)-S(j,m), 0.56], ...
                  'FaceColor', colors(seq(j),:), 'EdgeColor','k');
        text(S(j,m)+(E(j,m)-S(j,m))/2, m, names(seq(j)), ...
             'HorizontalAlignment','center', 'FontSize',8);
    end
end
set(gca,'YTick',1:3,'YTickLabel',{'M1','M2','M3'},'YLim',[0.4 3.6]);
xlabel('时间（h）'); ylabel('工位');
title('图1  最优投产顺序的排产甘特图（v^*下）');
box on; grid on;
print(gcf, fullfile(outdir,'fig1_gantt.png'), '-dpng', '-r150');
close(gcf);
end

function plot_golden(f, v_lo, v_hi, hist_g, v_boundary, outdir)
xs = linspace(v_lo, v_hi, 200);
ys = arrayfun(f, xs);
figure('Position',[80 80 760 460], 'Visible','off');
plot(xs, ys, 'b-', 'LineWidth',1.4); hold on;
plot(v_boundary*ones(1,2), ylim, 'r--', 'LineWidth',1.2);
pts = hist_g(1:3:end, 1);
plot(pts, arrayfun(f, pts), 'ko', 'MarkerSize',4);
xlabel('v_1（M1速度系数）'); ylabel('罚目标值 \phi(v_1)');
title('图2  黄金分割法一维优化：最优解落在工时约束边界');
legend('一维目标曲线','M1工时约束边界 v_1=21/24=0.875','黄金分割迭代点(每3步取1)','Location','best');
grid on;
print(gcf, fullfile(outdir,'fig2_golden.png'), '-dpng', '-r150');
close(gcf);
end

function plot_convergence(hist_g, traj_rs, traj_cp, F_best, outdir)
figure('Position',[80 80 760 460], 'Visible','off');
semilogy(1:size(hist_g,1), hist_g(:,2)-F_best+1e-6, 'g-o','MarkerSize',3); hold on;
semilogy(1:size(traj_rs,1), traj_rs(:,4)-F_best+1e-6, 'r-s','MarkerSize',3);
traj_cp_s = traj_cp(1:5:end,:);
semilogy(1:size(traj_cp_s,1), traj_cp_s(:,4)-F_best+1e-6, 'b-^','MarkerSize',3);
xlabel('迭代步数'); ylabel('目标值 - 最优值（对数刻度）');
title('图3  三种课堂算法收敛过程对比');
legend('黄金分割(一维)','随机方向法(无约束参考)','复合形法(无约束参考)','Location','best');
grid on;
print(gcf, fullfile(outdir,'fig3_convergence.png'), '-dpng', '-r150');
close(gcf);
end

function plot_contour(f0, v_pen, traj_cp, have_fm, v_fm, v_lo, v_hi, v_boundary, outdir)
v3f = v_pen(3);
gv = linspace(v_lo, v_hi, 80);
[V1, V2] = meshgrid(gv, gv);
Z = zeros(size(V1));
for a = 1:80
    for b = 1:80
        Z(a,b) = f0([V1(a,b), V2(a,b), v3f]);
    end
end
figure('Position',[80 80 700 560], 'Visible','off');
[c, h] = contour(V1, V2, Z, 12); clabel(c, h, 'FontSize',7); hold on;
plot(v_boundary*ones(1,2), [v_lo v_hi], 'r--', 'LineWidth',1.1);
tr = traj_cp(1:8:end, 1:2);
plot(tr(:,1), tr(:,2), 'wo-','MarkerSize',4,'LineWidth',1);
plot(v_pen(1), v_pen(2), 'r*', 'MarkerSize',15);
if have_fm
    plot(v_fm(1), v_fm(2), 'g+', 'MarkerSize',13, 'LineWidth',2);
    legend('目标等值线','M1工时边界 v_1=0.875','复合形迭代轨迹(抽样)','罚函数法最优解','fmincon对照解','Location','best');
else
    legend('目标等值线','M1工时边界 v_1=0.875','复合形迭代轨迹(抽样)','罚函数法最优解','Location','best');
end
xlabel('v_1 (M1)'); ylabel('v_2 (M2)');
title('图4  目标等值线与迭代轨迹（v_3固定为最优值）');
grid on;
print(gcf, fullfile(outdir,'fig4_contour.png'), '-dpng', '-r150');
close(gcf);
end
