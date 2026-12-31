// TinyGPT-IT 推理核: 2层 / d=128 / 4头 / d_ff=512, 逐 token + KV cache
// 定点: 激活 Q16(int32), 权重 Q12(int16); MAC 阵列 16 路
// 注意: 存储器按组合读建模(仿真用)。上 FPGA/ASIC 需改为同步 SRAM。
module tinygpt (
    input  wire        clk,
    input  wire        rst,
    input  wire        in_valid,   // ready 时有效: 送入一个 token, 位置自动递增
    input  wire [7:0]  in_token,
    output wire        ready,
    output reg         out_valid,  // 该位置的贪心预测
    output reg  [7:0]  out_token
);
`include "params.vh"
    // ---------- 只读存储 ----------
    reg [255:0]       wmem [0:WLINES-1];
    reg signed [31:0] bmem [0:NBIAS-1];
    reg signed [15:0] gam  [0:639];
    reg signed [31:0] bet  [0:639];
    reg signed [15:0] emb  [0:VOCAB*128-1];
    reg signed [15:0] pemb [0:1024*128-1];
    reg signed [31:0] gtab [0:4096];
    reg [19:0]        etab [0:255];
    initial begin
        $readmemh("build/wmem.hex", wmem);  $readmemh("build/bias.hex", bmem);
        $readmemh("build/gamma.hex", gam);  $readmemh("build/beta.hex", bet);
        $readmemh("build/emb.hex", emb);    $readmemh("build/pos.hex", pemb);
        $readmemh("build/gelu.hex", gtab);  $readmemh("build/exp2.hex", etab);
    end
    // ---------- 读写存储 ----------
    reg signed [31:0] x  [0:127];            // 残差流
    reg signed [31:0] a  [0:511];            // 矩阵乘输入
    reg signed [31:0] b  [0:511];            // 矩阵乘输出
    reg signed [31:0] km [0:2*1024*128-1];
    reg signed [31:0] vm [0:2*1024*128-1];
    reg signed [31:0] zs [0:1023];           // 注意力分数(log2 域)

    localparam IDLE=0, EMBED=1, LN_SUM=2, LN_VAR=3, LN_SQRT=4, LN_DIV=5, LN_APPLY=6,
               MV=7, KV=8, ATT_Z=9, ATT_V=10, ATT_DIV=11, ATT_OUT=12, ADD=13, GELU=14,
               ARGMAX=15, DIV=16;
    reg [4:0]  st, ret;
    reg [2:0]  step;           // 一层内的第几步
    reg        layer, final_pass;
    reg [10:0] pos;
    reg [7:0]  tok;
    reg [10:0] i, j;
    reg [1:0]  head;
    assign ready = (st == IDLE) && (pos < 1024);

    // ---------- 串行除法器 / 开方 ----------
    reg [40:0] dividend, quot;
    reg [40:0] rem, divisor;
    reg [6:0]  cnt;
    reg signed [63:0] sum, var_q;
    reg [31:0] root;
    wire [31:0] trial = root | (32'd1 << cnt[4:0]);
    wire [40:0] rem_sh = {rem[39:0], dividend[40]};

    // ---------- LayerNorm ----------
    wire [2:0]  ln_id = final_pass ? 3'd4 : {1'b0, layer, step[2]};  // step<4: ln1, 否则 ln2
    wire [9:0]  ln_ix = {ln_id, i[6:0]};
    wire signed [31:0] mean = 32'(sum >>> 7);
    wire signed [63:0] dx   = 64'(x[i[6:0]] - mean);
    wire signed [63:0] nrm  = (dx * $signed({23'd0, quot})) >>> 16;
    wire signed [63:0] lny  = ((nrm * 64'(gam[ln_ix])) >>> 12) + 64'(bet[ln_ix]);

    // ---------- 矩阵向量乘 (16路) ----------
    reg [3:0]  mv_id;          // 0..3 层0, 4..7 层1, 8 输出头
    reg [9:0]  rows, cols, row;
    reg [5:0]  col;            // 以 16 为单位
    reg [14:0] waddr;
    reg [11:0] baddr;
    reg signed [63:0] acc;
    reg signed [63:0] lane_sum;
    wire [255:0] wline = wmem[waddr];
    integer n;
    always @* begin
        lane_sum = 0;
        for (n = 0; n < 16; n = n + 1)
            lane_sum = lane_sum + 64'($signed(wline[16*n +: 16])) * 64'(a[{col[4:0], n[3:0]}]);
    end
    wire signed [63:0] mv_res = ((acc + lane_sum + 64'sd2048) >>> 12) + 64'(bmem[baddr]);

    function [31:0] wbase(input [3:0] id);
        case (id)
            0: wbase=WB0; 1: wbase=WB1; 2: wbase=WB2; 3: wbase=WB3; 4: wbase=WB4;
            5: wbase=WB5; 6: wbase=WB6; 7: wbase=WB7; default: wbase=WB8;
        endcase
    endfunction
    function [31:0] bbase(input [3:0] id);
        case (id)
            0: bbase=BB0; 1: bbase=BB1; 2: bbase=BB2; 3: bbase=BB3; 4: bbase=BB4;
            5: bbase=BB5; 6: bbase=BB6; 7: bbase=BB7; default: bbase=BB8;
        endcase
    endfunction
    task start_mv(input [3:0] id, input [9:0] r, input [9:0] c);
        begin
            mv_id <= id; rows <= r; cols <= c; row <= 0; col <= 0; acc <= 0;
            waddr <= 15'(wbase(id)); baddr <= 12'(bbase(id)); st <= MV;
        end
    endtask

    // ---------- 注意力 (每头 32 维, 每拍 16 路) ----------
    reg        half;
    reg signed [31:0] maxz;
    reg signed [63:0] dot, av [0:31];
    reg [31:0] sumw;
    wire [17:0] kbase = {layer, j[9:0], head, half, 4'd0};
    reg signed [63:0] dot_lane;
    always @* begin
        dot_lane = 0;
        for (n = 0; n < 16; n = n + 1)
            dot_lane = dot_lane + 64'(km[kbase + 18'(n)]) * 64'(b[{2'd0, head, half, n[3:0]}]);
    end
    wire signed [63:0] dot_all = dot + dot_lane;
    wire signed [31:0] zval = 32'(((dot_all >>> 16) * 64'sd16713) >>> 16);  // /sqrt(32)*log2(e)
    wire [31:0] zd   = maxz - zs[j[9:0]];
    wire [19:0] ew   = (zd[31:16] >= 31) ? 20'd0 : (etab[zd[15:8]] >> zd[20:16]);
    wire signed [63:0] avq = ((av[i[4:0]] >>> 16) * $signed({23'd0, quot})) >>> 24;

    // ---------- GELU ----------
    wire signed [31:0] gx = b[i[8:0]];
    wire signed [31:0] gt = gx + 32'sd524288;
    wire [11:0] gi = gt[19:8];
    wire signed [63:0] gdiff = 64'(gtab[13'(gi) + 13'd1] - gtab[13'(gi)]);
    wire signed [31:0] gy = (gx >= 32'sd524288) ? gx : (gx < -32'sd524288) ? 32'sd0 :
                            gtab[13'(gi)] + 32'((gdiff * $signed({56'd0, gt[7:0]})) >>> 8);

    reg signed [31:0] best;

    always @(posedge clk) begin
        out_valid <= 0;
        if (rst) begin
            st <= IDLE; pos <= 0;
        end else case (st)
        IDLE: if (in_valid && ready) begin
            tok <= in_token; i <= 0; layer <= 0; final_pass <= 0; step <= 0; st <= EMBED;
        end
        EMBED: begin
            x[i[6:0]] <= (32'(emb[32'(tok)*128 + 32'(i)]) + 32'(pemb[{pos[9:0], i[6:0]}])) <<< 4;
            if (i == 127) begin i <= 0; sum <= 0; st <= LN_SUM; end else i <= i + 1;
        end
        // ----- LayerNorm: x -> a -----
        LN_SUM: begin
            sum <= sum + 64'(x[i[6:0]]);
            if (i == 127) begin i <= 0; var_q <= 0; st <= LN_VAR; end else i <= i + 1;
        end
        LN_VAR: begin
            var_q <= var_q + dx * dx;
            if (i == 127) begin i <= 0; root <= 0; cnt <= 31; st <= LN_SQRT; end else i <= i + 1;
        end
        LN_SQRT: begin
            if (64'(trial) * 64'(trial) <= 64'(var_q >>> 7)) root <= trial;
            if (cnt == 0) st <= LN_DIV; else cnt <= cnt - 1;
        end
        LN_DIV: begin
            dividend <= 41'h1_0000_0000; divisor <= (root == 0) ? 41'd1 : 41'(root);
            rem <= 0; quot <= 0; cnt <= 40; ret <= LN_APPLY; st <= DIV;
        end
        DIV: begin
            dividend <= dividend << 1;
            if (rem_sh >= divisor) begin rem <= rem_sh - divisor; quot <= {quot[39:0], 1'b1}; end
            else begin rem <= rem_sh; quot <= {quot[39:0], 1'b0}; end
            if (cnt == 0) st <= ret; else cnt <= cnt - 1;
        end
        LN_APPLY: begin
            a[9'(i)] <= 32'(lny);
            if (i == 127) begin
                i <= 0;
                if (final_pass)    start_mv(4'd8, 10'(VOCAB), 10'd128);
                else if (!step[2]) start_mv({1'b0, layer, 2'd0}, 10'd384, 10'd128);
                else               start_mv({1'b0, layer, 2'd2}, 10'd512, 10'd128);
            end else i <= i + 1;
        end
        // ----- b = W a + bias -----
        MV: begin
            waddr <= waddr + 1;
            if (col == 6'((cols >> 4) - 1)) begin
                b[row[8:0]] <= 32'(mv_res);
                acc <= 0; col <= 0; baddr <= baddr + 1;
                if (row == rows - 1) begin
                    i <= 0;
                    if (mv_id == 8) begin st <= ARGMAX; i <= 2; end
                    else case (mv_id[1:0])
                        2'd0: st <= KV;
                        2'd1, 2'd3: st <= ADD;
                        2'd2: st <= GELU;
                    endcase
                end else row <= row + 1;
            end else begin
                acc <= acc + lane_sum; col <= col + 1;
            end
        end
        // ----- 注意力 -----
        KV: begin
            km[{layer, pos[9:0], i[6:0]}] <= b[9'd128 + 9'(i)];
            vm[{layer, pos[9:0], i[6:0]}] <= b[9'd256 + 9'(i)];
            if (i == 127) begin
                head <= 0; j <= 0; half <= 0; dot <= 0; maxz <= 32'sh8000_0000; st <= ATT_Z;
            end else i <= i + 1;
        end
        ATT_Z: begin
            half <= ~half;
            if (!half) dot <= dot_lane;
            else begin
                dot <= 0;
                zs[j[9:0]] <= zval;
                if (zval > maxz) maxz <= zval;
                if (j == pos) begin
                    j <= 0; sumw <= 0; st <= ATT_V;
                    for (n = 0; n < 32; n = n + 1) av[n] <= 0;
                end else j <= j + 1;
            end
        end
        ATT_V: begin
            half <= ~half;
            for (n = 0; n < 16; n = n + 1)
                av[{half, n[3:0]}] <= av[{half, n[3:0]}]
                    + $signed({44'd0, ew}) * 64'(vm[kbase + 18'(n)]);
            if (half) begin
                sumw <= sumw + 32'(ew);
                if (j == pos) st <= ATT_DIV; else j <= j + 1;
            end
        end
        ATT_DIV: begin
            dividend <= 41'h100_0000_0000; divisor <= 41'(sumw);
            rem <= 0; quot <= 0; cnt <= 40; i <= 0; ret <= ATT_OUT; st <= DIV;
        end
        ATT_OUT: begin
            a[{2'd0, head, i[4:0]}] <= 32'(avq);
            if (i == 31) begin
                i <= 0; j <= 0; half <= 0; dot <= 0; maxz <= 32'sh8000_0000;
                if (head == 3) start_mv({1'b0, layer, 2'd1}, 10'd128, 10'd128);
                else begin head <= head + 1; st <= ATT_Z; end
            end else i <= i + 1;
        end
        // ----- 残差相加 -----
        ADD: begin
            x[i[6:0]] <= x[i[6:0]] + b[9'(i)];
            if (i == 127) begin
                i <= 0; sum <= 0;
                if (mv_id[1:0] == 2'd1) begin step <= 4; st <= LN_SUM; end
                else begin
                    step <= 0; st <= LN_SUM;
                    if (layer) final_pass <= 1; else layer <= 1;
                end
            end else i <= i + 1;
        end
        GELU: begin
            a[i[8:0]] <= gy;
            if (i == 511) start_mv({1'b0, layer, 2'd3}, 10'd128, 10'd512);
            else i <= i + 1;
        end
        // ----- 贪心解码 (跳过 PAD/BOS) -----
        ARGMAX: begin
            if (i == 2 || b[i[8:0]] > best) begin
                best <= b[i[8:0]]; out_token <= i[7:0];
            end
            if (i == 11'(VOCAB - 1)) begin
                out_valid <= 1; pos <= pos + 1; st <= IDLE;
            end else i <= i + 1;
        end
        default: st <= IDLE;
        endcase
    end
endmodule
