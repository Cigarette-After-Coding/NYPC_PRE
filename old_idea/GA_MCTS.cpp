#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <chrono>
#include <filesystem>
#include <fstream>

using namespace std;

const int ROWS = 10;
const int COLS = 17;
const int RC = ROWS * COLS;
const int TARGET = 10;
const double C_PUCT = 1.5;
const int MAX_MOVES = 500;
const int MAX_NODES = 200000; // 메모리 풀 크기
const int MAX_CHILDREN = 502; // 최대 후보 수 + pass
const int MAX_DEPTH = 100;    // path 최대 깊이

// ================================
// GA 파라미터
// ================================
const float W_CELL   = 4.9700f;
const float W_STEAL  = 1.7590f;
const float W_CENTER = 0.0f;

// ================================
// 로거
// ================================
ofstream g_log;
void log_init(){
    filesystem::create_directories("./logs");
    g_log.open("./logs/log.txt", ios::app);
    g_log << "===== 시작 =====\n";
    g_log.flush();
}
template<typename T>
void log(const T& msg){
    if(g_log.is_open()){ g_log << msg << "\n"; g_log.flush(); }
}

// ================================
// 게임 상태
// ================================
struct Move { int r1,c1,r2,c2; };

struct State {
    int board[ROWS][COLS];
    int ownership[ROWS][COLS];
    int prefix[ROWS+1][COLS+1];
    int scores[2];
    int passes;

    void build_prefix(){
        memset(prefix,0,sizeof(prefix));
        for(int r=0;r<ROWS;r++)
            for(int c=0;c<COLS;c++)
                prefix[r+1][c+1]=board[r][c]
                    +prefix[r][c+1]+prefix[r+1][c]-prefix[r][c];
    }
    int rect_sum(int r1,int c1,int r2,int c2) const {
        return prefix[r2+1][c2+1]-prefix[r1][c2+1]
              -prefix[r2+1][c1]+prefix[r1][c1];
    }
    bool check_edges(int r1,int c1,int r2,int c2) const {
        bool rf=false,rb=false,cf=false,cb=false;
        for(int r=r1;r<=r2;r++)
            for(int c=c1;c<=c2;c++)
                if(board[r][c]!=0){
                    if(r==r1) rf=true;
                    if(r==r2) rb=true;
                    if(c==c1) cf=true;
                    if(c==c2) cb=true;
                }
        return rf&&rb&&cf&&cb;
    }
    int get_moves(Move* out) const {
        int cnt=0;
        for(int r1=0;r1<ROWS;r1++)
        for(int r2=r1;r2<ROWS;r2++){
            int c1=0;
            for(int c2=0;c2<COLS;c2++){
                int s=rect_sum(r1,c1,r2,c2);
                while(s>TARGET&&c1<c2){c1++;s=rect_sum(r1,c1,r2,c2);}
                if(s==TARGET&&c1<=c2&&check_edges(r1,c1,r2,c2))
                    out[cnt++]={r1,c1,r2,c2};
            }
        }
        return cnt;
    }
    void apply(int r1,int c1,int r2,int c2,int player){
        for(int r=r1;r<=r2;r++)
            for(int c=c1;c<=c2;c++){
                int prev=ownership[r][c];
                if(prev!=0&&prev!=player) scores[prev-1]--;
                ownership[r][c]=player;
                board[r][c]=0;
            }
        scores[player-1]+=(r2-r1+1)*(c2-c1+1);
        build_prefix();
    }
    bool is_terminal() const { return passes>=2; }
};

// ================================
// eval_move
// ================================
float eval_move(const State& s, const Move& m, int player){
    int opp = 3-player;
    int cells = (m.r2-m.r1+1)*(m.c2-m.c1+1);
    int steal=0;
    for(int r=m.r1;r<=m.r2;r++)
        for(int c=m.c1;c<=m.c2;c++)
            if(s.ownership[r][c]==opp) steal++;

    float mr=(m.r1+m.r2)/2.0f, mc=(m.c1+m.c2)/2.0f;
    float center = 1.0f/(1.0f+abs(mr-(ROWS-1)/2.0f)+abs(mc-(COLS-1)/2.0f));

    // 뺏힐 위험도: 내가 이 수를 두면 상대가 최대 몇 칸 뺏을 수 있는지
    State tmp = s;
    tmp.apply(m.r1,m.c1,m.r2,m.c2,player);
    Move opp_moves[MAX_MOVES];
    int on = tmp.get_moves(opp_moves);
    int max_risk = 0;
    for(int i=0;i<on;i++){
        int risk=0;
        for(int r=opp_moves[i].r1;r<=opp_moves[i].r2;r++)
            for(int c=opp_moves[i].c1;c<=opp_moves[i].c2;c++)
                if(tmp.ownership[r][c]==player) risk++;
        max_risk = max(max_risk, risk);
    }

    return W_CELL*cells + W_STEAL*steal + W_CENTER*center - W_CELL*max_risk;
}

// ================================
// MCTS - 메모리 풀 + 고정 배열
// ================================
struct MCTSNode {
    int r1,c1,r2,c2;
    float prior;
    int visit_count;
    float value_sum;
    int children[MAX_CHILDREN]; // 인덱스로 관리
    int num_children;
    int parent;
    bool is_expanded;
    bool is_pass;

    void init(int r1_,int c1_,int r2_,int c2_,float prior_,int parent_){
        r1=r1_; c1=c1_; r2=r2_; c2=c2_;
        prior=prior_; visit_count=0; value_sum=0.0f;
        num_children=0; parent=parent_; is_expanded=false;
        is_pass=(r1==-1);
    }
    float value() const { return visit_count>0?value_sum/visit_count:0.0f; }
    float ucb(int pv) const {
        return value()+C_PUCT*prior*sqrtf((float)pv)/(1+visit_count);
    }
};

// 메모리 풀
MCTSNode node_pool[MAX_NODES];
int pool_size;

int alloc_node(int r1,int c1,int r2,int c2,float prior,int parent){
    int idx=pool_size++;
    node_pool[idx].init(r1,c1,r2,c2,prior,parent);
    return idx;
}

void reset_pool(){
    pool_size=0;
}

// ================================
// Game
// ================================
class Game {
private:
    State st;
    bool first;
    bool passed;
    int turn_count;

    int my_player() const { return first?1:2; }
    int opp_player() const { return first?2:1; }

    void expand_node(int idx, const State& cur_s, const Move* moves, int n, int player){
        MCTSNode& node=node_pool[idx];
        float total=0;
        float sc[MAX_MOVES];
        for(int i=0;i<n;i++){
            sc[i]=max(eval_move(cur_s,moves[i],player), 0.01f);
            total+=sc[i];
        }
        for(int i=0;i<n;i++){
            int child=alloc_node(moves[i].r1,moves[i].c1,moves[i].r2,moves[i].c2,
                                 sc[i]/total, idx);
            node.children[node.num_children++]=child;
        }
        int pass_node=alloc_node(-1,-1,-1,-1, 0.01f, idx);
        node.children[node.num_children++]=pass_node;
        node.is_expanded=true;
    }

    // rollout: 현재 player 기준으로 value 반환
    float rollout(State s, int player, int my_p){
        int start_player=player;
        Move moves[MAX_MOVES];
        for(int d=0;d<200&&!s.is_terminal();d++){
            int n=s.get_moves(moves);
            if(n==0){ s.passes++; player=3-player; continue; }
            int bi=0;
            if(player==my_p){
                float best=-1e9f;
                for(int i=0;i<n;i++){
                    float sc=eval_move(s,moves[i],player);
                    if(sc>best){best=sc;bi=i;}
                }
            } else {
                int best_steal=-1;
                for(int i=0;i<n;i++){
                    int steal=0;
                    for(int r=moves[i].r1;r<=moves[i].r2;r++)
                        for(int c=moves[i].c1;c<=moves[i].c2;c++)
                            if(s.ownership[r][c]==my_p) steal++;
                    if(steal>best_steal){best_steal=steal;bi=i;}
                }
            }
            s.apply(moves[bi].r1,moves[bi].c1,moves[bi].r2,moves[bi].c2,player);
            s.passes=0;
            player=3-player;
        }
        // start_player 기준으로 반환
        int sp_score=s.scores[start_player-1];
        int opp_score=s.scores[3-start_player-1];
        return sp_score>opp_score?1.0f:(sp_score<opp_score?-1.0f:0.0f);
    }

    float simulate(int root_idx, int my_p){
        int node_idx=root_idx;
        // path를 고정 배열로
        int path[MAX_DEPTH];
        int path_len=0;
        path[path_len++]=node_idx;

        State s=st;
        int player=my_p;

        // Selection - 표준 MCTS: 각 노드는 자신을 선택한 플레이어 기준 value
        while(node_pool[node_idx].is_expanded&&!s.is_terminal()){
            MCTSNode& node=node_pool[node_idx];
            int best_idx=-1;
            float best_s=-1e18f;
            for(int i=0;i<node.num_children;i++){
                int ci=node.children[i];
                MCTSNode& ch=node_pool[ci];
                float sc=ch.value()+C_PUCT*ch.prior*sqrtf((float)node.visit_count)/(1+ch.visit_count);
                if(sc>best_s){best_s=sc;best_idx=ci;}
            }
            if(best_idx<0) break;
            node_idx=best_idx;
            if(path_len<MAX_DEPTH) path[path_len++]=node_idx;

            MCTSNode& child=node_pool[node_idx];
            if(child.is_pass){ s.passes++; }
            else { s.apply(child.r1,child.c1,child.r2,child.c2,player); s.passes=0; }
            player=3-player;
        }

        float value;
        if(s.is_terminal()){
            int sp=s.scores[player-1], opp=s.scores[3-player-1];
            value=sp>opp?1.0f:(sp<opp?-1.0f:0.0f);
        } else {
            Move moves[MAX_MOVES];
            int n=s.get_moves(moves);
            if(!node_pool[node_idx].is_expanded && pool_size+n+1<MAX_NODES)
                expand_node(node_idx,s,moves,n,player);
            value=rollout(s,player,my_p);
        }

        // 표준 backprop: 올라가면서 부호 반전
        for(int i=path_len-1;i>=0;i--){
            node_pool[path[i]].visit_count++;
            node_pool[path[i]].value_sum+=value;
            value=-value;
        }
        return value;
    }

public:
    Game()=default;

    Game(const vector<vector<int>>& b, bool first)
        : first(first),passed(false),turn_count(0){
        memset(st.ownership,0,sizeof(st.ownership));
        st.scores[0]=st.scores[1]=0;
        st.passes=0;
        for(int r=0;r<ROWS;r++)
            for(int c=0;c<COLS;c++)
                st.board[r][c]=b[r][c];
        st.build_prefix();
        log("게임 시작: "+string(first?"FIRST":"SECOND"));
    }

    vector<int> calculateMove(int myTime, int){
        auto t_start=chrono::high_resolution_clock::now();

        int my_p=my_player();
        reset_pool();
        int root=alloc_node(-2,-2,-2,-2,1.0f,-1); // root

        Move moves[MAX_MOVES];
        int n_moves=st.get_moves(moves);
        expand_node(root,st,moves,n_moves,my_p);

        // 남은 시간 적으면 budget 줄이기 (최대 300ms, 남은시간의 25%)
        double budget_ms = min(300.0, myTime * 0.25);

        int sims=0;
        while(true){
            if(pool_size+MAX_CHILDREN>=MAX_NODES) break;
            auto now=chrono::high_resolution_clock::now();
            if(chrono::duration<double,milli>(now-t_start).count()>=budget_ms) break;
            simulate(root,my_p);
            sims++;
        }

        auto t_end=chrono::high_resolution_clock::now();
        int ms=(int)chrono::duration<double,milli>(t_end-t_start).count();

        MCTSNode& root_node=node_pool[root];
        int best_idx=-1;
        int best_visits=0;
        for(int i=0;i<root_node.num_children;i++){
            int ci=root_node.children[i];
            if(node_pool[ci].is_pass) continue;
            if(node_pool[ci].visit_count>best_visits){
                best_visits=node_pool[ci].visit_count;
                best_idx=ci;
            }
        }

        // 상위 5개 후보 로그
        vector<pair<int,int>> candidates; // (visit_count, idx)
        for(int i=0;i<root_node.num_children;i++){
            int ci=root_node.children[i];
            if(node_pool[ci].is_pass) continue;
            candidates.push_back({node_pool[ci].visit_count, ci});
        }
        sort(candidates.rbegin(), candidates.rend());
        string cand_log="후보: ";
        for(int i=0;i<min((int)candidates.size(),5);i++){
            int ci=candidates[i].second;
            MCTSNode& cn=node_pool[ci];
            int cells=(cn.r2-cn.r1+1)*(cn.c2-cn.c1+1);
            cand_log+="("+to_string(cn.r1)+","+to_string(cn.c1)+"~"
                      +to_string(cn.r2)+","+to_string(cn.c2)+")"
                      +"="+to_string(cells)+"칸"
                      +"v"+to_string(candidates[i].first)
                      +" ";
        }
        log(cand_log);
        vector<int> result={-1,-1,-1,-1};
        if(best_idx>=0)
            result={node_pool[best_idx].r1,node_pool[best_idx].c1,
                    node_pool[best_idx].r2,node_pool[best_idx].c2};

        turn_count++;
        string move_str = result[0]==-1 ? "PASS" :
            "("+to_string(result[0])+","+to_string(result[1])+"~"
           +to_string(result[2])+","+to_string(result[3])+")";
        log("[턴"+to_string(turn_count)+"] "
            +to_string(ms)+"ms, 시뮬: "+to_string(sims)+"회"
            +", 선택: "+move_str
            +", 남은: "+to_string(myTime)+"ms"
            +", 스코어 내:"+to_string(st.scores[my_p-1])
            +" 상대:"+to_string(st.scores[2-my_p]));

        return result;
    }

    void updateOpponentAction(const vector<int>& action,int){
        updateMove(action[0],action[1],action[2],action[3],false);
    }
    void updateMove(int r1,int c1,int r2,int c2,bool isMyMove){
        if(r1==-1&&c1==-1&&r2==-1&&c2==-1){passed=true;return;}
        int player=isMyMove?my_player():opp_player();
        st.apply(r1,c1,r2,c2,player);
        st.passes=0;
        passed=false;
    }
};

int main(){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    log_init();
    log("파라미터: cell="+to_string(W_CELL)
        +" steal="+to_string(W_STEAL)
        +" center="+to_string(W_CENTER));

    Game game;
    bool first=false;

    while(true){
        string line;
        getline(cin,line);
        istringstream iss(line);
        string command;
        if(!(iss>>command)) continue;

        if(command=="READY"){
            string turn; iss>>turn;
            first=(turn=="FIRST");
            cout<<"OK"<<endl;
        } else if(command=="INIT"){
            vector<vector<int>> board;
            string row;
            while(iss>>row){
                vector<int> br;
                for(char c:row) br.push_back(c-'0');
                board.push_back(br);
            }
            game=Game(board,first);
        } else if(command=="TIME"){
            int myTime,oppTime; iss>>myTime>>oppTime;
            vector<int> ret=game.calculateMove(myTime,oppTime);
            game.updateMove(ret[0],ret[1],ret[2],ret[3],true);
            cout<<ret[0]<<" "<<ret[1]<<" "<<ret[2]<<" "<<ret[3]<<endl;
        } else if(command=="OPP"){
            int r1,c1,r2,c2,t; iss>>r1>>c1>>r2>>c2>>t;
            game.updateOpponentAction({r1,c1,r2,c2},t);
        } else if(command=="FINISH"){
            log("===== 종료 =====");
            break;
        }
    }
    return 0;
}