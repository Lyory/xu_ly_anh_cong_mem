function [x, flag, relres] = lsqr(A, B)
% Octave 7 chưa có lsqr. alignLD.m chỉ giải bình phương tối thiểu với A có 4 cột:
% lsqr của MATLAB (tối đa min(20, 4) vòng) hội tụ về đúng nghiệm A\B.
x = A \ B;
flag = 0;
relres = norm(B - A * x) / norm(B);
end
