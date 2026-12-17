function Xdot = eom(X,F,M)
    
    temp = num2cell(F);
    [Fx,Fy,Fz] = temp(:);

    temp = num2cell(M);
    [L,M,N] = temp(:);
    
    ub = X(1,:);
    vb = X(2,:);
    wb = X(3,:);

    q0 = X(10,:);
    q1 = X(11,:);
    q2 = X(12,:);
    q3 = X(13,:);
    p = X(4,:);
    q = X(5,:);
    r = X(6,:);

    

    u_dot = Fx ./ m - q .* wb + r .* vb;
    v_dot = Fy ./ m - r .* ub + p .* wb;
    w_dot = Fz ./ m - p .* vb + q .* ub;

    p_dot = L ./ Ixx;
    q_dot = (M - (Ixx - It) .* p .* r) ./ It;
    r_dot = (N + (Ixx - It) .* p .* q) ./ It;

    q0_dot = 0.5 * ( -p*q1 - q*q2 - r*q3 );
    q1_dot = 0.5 * (  p*q0 + r*q2 - q*q3 );
    q2_dot = 0.5 * (  q*q0 - r*q1 + p*q3 );
    q3_dot = 0.5 * (  r*q0 + q*q1 - p*q2 );

    R = [ q0^2+q1^2+q2^2+q3^2,  0,                    0,                    0;
        0,                    q0^2+q1^2-q2^2-q3^2,  2*q1*q2-2*q0*q3,      2*q1*q3+2*q0*q2;
        0,                    2*q1*q2+2*q0*q3,      q0^2-q1^2+q2^2-q3^2,  2*q2*q3-2*q0*q1;
        0,                    2*q1*q3-2*q0*q2,      2*q2*q3+2*q0*q1,      q0^2-q1^2-q2^2+q3^2 ];


    tmp = num2cell(R * [0; ub; vb; wb]);
    [~, x_dot, y_dot, z_dot] = tmp{:};

    Xdot = [u_dot; v_dot; w_dot; p_dot; q_dot; r_dot; x_dot; y_dot; z_dot; q0_dot; q1_dot; q2_dot; q3_dot; q4_dot];
end
 