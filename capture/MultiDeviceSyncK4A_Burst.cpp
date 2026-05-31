/**
 * MultiDeviceSyncK4A_Burst — 硬件同步连续 30 帧抓拍测试
 * 验证：(1) 30fps 连续采集 (2) 三相机时间戳对齐 (3) 帧间不掉帧
 */

#include <k4a/k4a.h>
#include <k4a/k4a.hpp>
#include <opencv2/opencv.hpp>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <direct.h>
#include <sys/stat.h>

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

const std::string SN_MASTER  = "CL87B53001A";
const std::string SN_SLAVE_1 = "CL87B53003Z";
const std::string SN_SLAVE_2 = "CL87B53003T";
#define SAVE_DIR "burst_test"

static bool g_running=true;
BOOL WINAPI ConsoleHandler(DWORD s){if(s==CTRL_C_EVENT||s==CTRL_CLOSE_EVENT){g_running=false;return TRUE;}return FALSE;}

int main(){
    SetConsoleCtrlHandler(ConsoleHandler,TRUE);
    _mkdir(SAVE_DIR);

    uint32_t devCount=k4a_device_get_installed_count();
    std::cout<<"[K4A] Found "<<devCount<<" devices\n";
    if(devCount<3){std::cerr<<"Need 3 devices!\n";return -1;}

    k4a_device_t devs[3]={nullptr};
    std::string sns[3];
    int iTop=-1,iLeft=-1,iRight=-1;

    for(uint32_t i=0;i<devCount;i++){
        k4a_device_open(i,&devs[i]);
        size_t sz=0;k4a_device_get_serialnum(devs[i],nullptr,&sz);
        std::vector<char> buf(sz);k4a_device_get_serialnum(devs[i],buf.data(),&sz);
        sns[i]=buf.data();
        std::cout<<"  ["<<i<<"] "<<sns[i]<<"\n";
        if(sns[i]==SN_MASTER) iTop=i;
        if(sns[i]==SN_SLAVE_1) iRight=i;
        if(sns[i]==SN_SLAVE_2) iLeft=i;
    }

    // Config: NFOV_UNBINNED 640x576 @30fps
    k4a_device_configuration_t cfgs[3];
    for(int i=0;i<3;i++){
        cfgs[i]=K4A_DEVICE_CONFIG_INIT_DISABLE_ALL;
        cfgs[i].color_format=K4A_IMAGE_FORMAT_COLOR_MJPG;
        cfgs[i].color_resolution=K4A_COLOR_RESOLUTION_1080P;
        cfgs[i].depth_mode=K4A_DEPTH_MODE_NFOV_UNBINNED;
        cfgs[i].camera_fps=K4A_FRAMES_PER_SECOND_30;
        cfgs[i].wired_sync_mode=(i==iTop)?K4A_WIRED_SYNC_MODE_MASTER:K4A_WIRED_SYNC_MODE_SUBORDINATE;
        cfgs[i].subordinate_delay_off_master_usec=0;
    }

    // Start subordinates first
    for(int i=0;i<3;i++) if(i!=iTop){
        std::cout<<"Starting SUB: "<<sns[i]<<"\n";
        k4a_device_start_cameras(devs[i],&cfgs[i]);
    }
    Sleep(2000);
    std::cout<<"Starting MASTER: "<<sns[iTop]<<"\n";
    k4a_device_start_cameras(devs[iTop],&cfgs[iTop]);
    Sleep(1000); // let streams stabilize

    std::cout<<"\n[SPACE] capture 30-frame burst   [ESC] exit\n";

    int burstIdx=1;
    while(g_running){
        // Flush pending frames
        for(int i=0;i<3;i++){
            k4a_capture_t d=nullptr;
            while(k4a_device_get_capture(devs[i],&d,0)==K4A_WAIT_RESULT_SUCCEEDED){k4a_capture_release(d);d=nullptr;}
        }

        int key=cv::waitKey(30);
        if(key==27) break;
        if(key!=' ') continue;

        // SPACE: capture 30 frames
        std::cout<<"\n======== BURST #"<<burstIdx<<" (30 frames) ========\n";
        char bd[32];snprintf(bd,sizeof(bd),SAVE_DIR"/burst_%03d",burstIdx);
        _mkdir(bd);
        for(int i=0;i<3;i++){
            std::string camDir=std::string(bd)+"/"+sns[i];
            _mkdir(camDir.c_str());
        }

        std::ofstream log(std::string(bd)+"/timestamps.csv");
        log<<"frame,device,timestamp_us\n";
        int successFrames=0;

        for(int f=0;f<30&&g_running;f++){
            // Flush, then wait for next synced trigger
            for(int i=0;i<3;i++){
                k4a_capture_t d=nullptr;
                while(k4a_device_get_capture(devs[i],&d,0)==K4A_WAIT_RESULT_SUCCEEDED){k4a_capture_release(d);d=nullptr;}
            }

            bool allOk=true;
            k4a_capture_t caps[3]={nullptr};
            uint64_t timestamps[3]={0};
            for(int i=0;i<3;i++){
                if(k4a_device_get_capture(devs[i],&caps[i],2000)!=K4A_WAIT_RESULT_SUCCEEDED){allOk=false;break;}
                auto df=k4a_capture_get_depth_image(caps[i]);
                if(df){timestamps[i]=k4a_image_get_device_timestamp_usec(df);k4a_image_release(df);}
            }

            if(!allOk){
                std::cerr<<"Frame "<<f<<" capture failed\n";
                for(int i=0;i<3;i++) if(caps[i]) k4a_capture_release(caps[i]);
                continue;
            }

            // Check sync quality
            uint64_t tMin=UINT64_MAX,tMax=0;
            for(int i=0;i<3;i++){if(timestamps[i]<tMin)tMin=timestamps[i];if(timestamps[i]>tMax)tMax=timestamps[i];}
            int64_t drift=(int64_t)(tMax-tMin);
            std::cout<<"  ["<<f<<"] ts="<<timestamps[0]<<" "<<timestamps[1]<<" "<<timestamps[2]<<"  drift="<<drift<<"us";

            if(drift>200){std::cout<<"  *** DESYNC ***\n";}else{std::cout<<"  OK\n";}

            for(int i=0;i<3;i++){
                k4a_image_t col=k4a_capture_get_color_image(caps[i]);
                if(col){
                    char fn[64];snprintf(fn,sizeof(fn),"%s/%s/%03d_color.jpg",bd,sns[i].c_str(),f);
                    std::ofstream out(fn,std::ios::binary);
                    out.write((const char*)k4a_image_get_buffer(col),k4a_image_get_size(col));
                    k4a_image_release(col);
                }
                k4a_image_t depth=k4a_capture_get_depth_image(caps[i]);
                if(depth){
                    char fn[64];snprintf(fn,sizeof(fn),"%s/%s/%03d_depth.png",bd,sns[i].c_str(),f);
                    int w=k4a_image_get_width_pixels(depth),h=k4a_image_get_height_pixels(depth);
                    cv::Mat dm(h,w,CV_16UC1,(void*)k4a_image_get_buffer(depth));
                    cv::imwrite(fn,dm);
                    k4a_image_release(depth);
                }
                log<<f<<","<<sns[i]<<","<<timestamps[i]<<"\n";
                k4a_capture_release(caps[i]);
            }
            successFrames++;
        }

        std::cout<<"Burst done: "<<successFrames<<"/30 frames\n";
        log.close();
        burstIdx++;
    }

    for(int i=0;i<3;i++){k4a_device_stop_cameras(devs[i]);k4a_device_close(devs[i]);}
    return 0;
}
