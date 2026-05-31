///**
// * Orbbec Femto Bolt - 纯净 ICP 版 (移除标定板干扰)
// * 逻辑说明：
// * 1. 彻底禁用标定板检测 (防止角点歧义导致的旋转错位)。
// * 2. 信任代码中硬编码的 GetRGBMatrix 作为初始对齐。
// * 3. 使用 ICP 算法在初始对齐基础上进行“微调吸附”。
// */
//
//#include <opencv2/opencv.hpp>
//#include <iostream>
//#include <fstream>
//#include <string>
//#include <vector>
//#include <direct.h> 
//#include <io.h>
//
// // ================== 用户配置区 ==================
//const std::string SN_MASTER = "CL87B53001A";  // 请确认你的SN是大写还是小写，通常大写保险
//const std::string SN_SLAVE_1 = "CL87B53003Z";
//const std::string SN_SLAVE_2 = "CL87B53003T";
//const std::string DATA_ROOT = "data";
//const int SKIP_STEP = 1;
//
//// ICP 参数配置
//const float ICP_DIST_THRESH = 0.05f * 0.05f; // 距离阈值 (5cm的平方)，超过这个距离的点不参与计算
//const int ICP_ITERATIONS = 2000;              // 迭代次数，适当增加以提高精度
//// ===========================================
//
//struct DeviceParams {
//    float fx, fy, cx, cy, scale;
//    cv::Mat d2c;
//};
//
//// 全局修正矩阵 (由 ICP 计算得出)
//cv::Mat g_correction_s1 = cv::Mat::eye(4, 4, CV_32F);
//cv::Mat g_correction_s2 = cv::Mat::eye(4, 4, CV_32F);
//bool g_is_calibrated = false;
//
//// 获取内参
//DeviceParams getParams(std::string sn) {
//    DeviceParams p;
//    // 默认参数
//    p.fx = 366.0f; p.fy = 366.0f; p.cx = 320.0f; p.cy = 288.0f; p.scale = 0.001f;
//    p.d2c = cv::Mat::eye(4, 4, CV_32F);
//
//    if (sn == SN_MASTER) {
//        p.fx = 504.116f; p.fy = 504.087f; p.cx = 325.858f; p.cy = 336.21f;
//        p.d2c = (cv::Mat_<float>(4, 4) <<
//            0.993898f, 0.013119f, -0.001088f, -0.032352f,
//            -0.012919f, 0.993811f, 0.110328f, -0.000994f,
//            0.002528f, -0.110304f, 0.993895f, 0.002317f,
//            0.0f, 0.0f, 0.0f, 1.0f);
//    }
//    else if (sn == SN_SLAVE_1) {
//        p.fx = 504.139f; p.fy = 504.173f; p.cx = 325.254f; p.cy = 341.729f;
//        p.d2c = (cv::Mat_<float>(4, 4) <<
//            0.994649f, 0.001093f, 0.005073f, -0.032484f,
//            -0.001610f, 0.994662f, 0.103178f, -0.001350f,
//            -0.004933f, -0.103185f, 0.994650f, 0.001826f,
//            0.0f, 0.0f, 0.0f, 1.0f);
//    }
//    else if (sn == SN_SLAVE_2) {
//        p.fx = 505.482f; p.fy = 505.44f; p.cx = 331.58f; p.cy = 341.356f;
//        p.d2c = (cv::Mat_<float>(4, 4) <<
//            0.994446f, 0.011628f, 0.002465f, -0.032910f,
//            -0.011823f, 0.994380f, 0.105206f, -0.000940f,
//            -0.001228f, -0.105228f, 0.994447f, 0.002283f,
//            0.0f, 0.0f, 0.0f, 1.0f);
//    }
//    return p;
//}
//
//// 获取 RGB 外参
//cv::Mat getRGBMatrix(std::string sn) {
//    if (sn == SN_MASTER) return cv::Mat::eye(4, 4, CV_32F);
//    if (sn == SN_SLAVE_1) {
//        return (cv::Mat_<float>(4, 4) <<
//            0.981820f, -0.000886f, -0.189814f, 0.325681f, // X (m)
//            -0.019718f, 0.994103f, -0.106631f, -0.007045f, // Y (m)
//            0.188789f, 0.108435f, 0.976013f, 0.036400f, // Z (m)
//            0.0f, 0.0f, 0.0f, 1.0f);
//    }
//    if (sn == SN_SLAVE_2) {
//        return (cv::Mat_<float>(4, 4) <<
//            0.941910f, -0.009681f, -0.335726f, 0.662179f, // X (m)
//            -0.000430f, 0.999549f, -0.030030f, -0.006992f, // Y (m)
//            0.335866f, 0.028430f, 0.941481f, 0.134030f, // Z (m)
//            0.0f, 0.0f, 0.0f, 1.0f);
//    }
//    return cv::Mat::eye(4, 4, CV_32F);
//}
//
//cv::Mat getBaseMatrix(std::string sn) {
//    if (sn == SN_MASTER) return cv::Mat::eye(4, 4, CV_32F);
//    DeviceParams p_slave = getParams(sn);
//    DeviceParams p_master = getParams(SN_MASTER);
//    cv::Mat d2c_slave = p_slave.d2c;
//    cv::Mat rgb_ext = getRGBMatrix(sn);
//    cv::Mat d2c_master_inv = p_master.d2c.inv();
//    return d2c_master_inv * rgb_ext * d2c_slave;
//}
//
//// SVD 刚体变换求解器
//cv::Mat estimateRigidTransform(const std::vector<cv::Point3f>& src, const std::vector<cv::Point3f>& dst) {
//    if (src.size() < 3 || src.size() != dst.size()) return cv::Mat::eye(4, 4, CV_32F);
//
//    cv::Point3f c_src(0, 0, 0), c_dst(0, 0, 0);
//    for (size_t i = 0; i < src.size(); i++) {
//        c_src += src[i];
//        c_dst += dst[i];
//    }
//    c_src *= 1.0 / src.size();
//    c_dst *= 1.0 / dst.size();
//
//    cv::Mat X = cv::Mat::zeros(3, (int)src.size(), CV_64F);
//    cv::Mat Y = cv::Mat::zeros(3, (int)dst.size(), CV_64F);
//    for (size_t i = 0; i < src.size(); i++) {
//        X.at<double>(0, (int)i) = src[i].x - c_src.x;
//        X.at<double>(1, (int)i) = src[i].y - c_src.y;
//        X.at<double>(2, (int)i) = src[i].z - c_src.z;
//        Y.at<double>(0, (int)i) = dst[i].x - c_dst.x;
//        Y.at<double>(1, (int)i) = dst[i].y - c_dst.y;
//        Y.at<double>(2, (int)i) = dst[i].z - c_dst.z;
//    }
//
//    cv::Mat H = X * Y.t();
//    cv::Mat W, U, Vt;
//    cv::SVDecomp(H, W, U, Vt);
//    cv::Mat R = Vt.t() * U.t();
//
//    if (cv::determinant(R) < 0) {
//        Vt.row(2) *= -1;
//        R = Vt.t() * U.t();
//    }
//
//    cv::Mat t_mat = (cv::Mat_<double>(3, 1) << c_dst.x, c_dst.y, c_dst.z) - R * (cv::Mat_<double>(3, 1) << c_src.x, c_src.y, c_src.z);
//    cv::Mat T = cv::Mat::eye(4, 4, CV_32F);
//    R.convertTo(T(cv::Rect(0, 0, 3, 3)), CV_32F);
//    t_mat.convertTo(T(cv::Rect(3, 0, 1, 3)), CV_32F);
//    return T;
//}
//
//// 刚体 ICP 核心逻辑
//cv::Mat runRigidICP(const std::vector<cv::Point3f>& src_pts, const std::vector<cv::Point3f>& dst_pts) {
//    if (src_pts.size() < 100 || dst_pts.size() < 100) return cv::Mat::eye(4, 4, CV_32F);
//
//    // 构建 KD-Tree
//    cv::Mat dst_mat((int)dst_pts.size(), 3, CV_32F);
//    for (size_t i = 0; i < dst_pts.size(); i++) {
//        dst_mat.at<float>((int)i, 0) = dst_pts[i].x;
//        dst_mat.at<float>((int)i, 1) = dst_pts[i].y;
//        dst_mat.at<float>((int)i, 2) = dst_pts[i].z;
//    }
//    cv::flann::Index flann_index(dst_mat, cv::flann::KDTreeIndexParams(1));
//
//    cv::Mat accum_T = cv::Mat::eye(4, 4, CV_32F);
//    std::vector<cv::Point3f> curr_src = src_pts;
//
//    for (int iter = 0; iter < ICP_ITERATIONS; iter++) {
//        std::vector<cv::Point3f> p_src, p_dst;
//        cv::Mat query((int)curr_src.size(), 3, CV_32F);
//
//        // 填充查询数据
//        for (size_t i = 0; i < curr_src.size(); ++i) {
//            query.at<float>((int)i, 0) = curr_src[i].x;
//            query.at<float>((int)i, 1) = curr_src[i].y;
//            query.at<float>((int)i, 2) = curr_src[i].z;
//        }
//
//        cv::Mat indices, dists;
//        flann_index.knnSearch(query, indices, dists, 1);
//
//        // 筛选匹配点对
//        for (int i = 0; i < indices.rows; i++) {
//            if (dists.at<float>(i, 0) < ICP_DIST_THRESH) {
//                p_src.push_back(curr_src[i]);
//                p_dst.push_back(dst_pts[indices.at<int>(i, 0)]);
//            }
//        }
//
//        if (p_src.size() < 50) break;
//
//        // 计算当前步的刚体变换
//        cv::Mat T_step = estimateRigidTransform(p_src, p_dst);
//
//        // 更新点云位置
//        for (auto& p : curr_src) {
//            cv::Mat pm = (cv::Mat_<float>(4, 1) << p.x, p.y, p.z, 1.0f);
//            cv::Mat pr = T_step * pm;
//            p.x = pr.at<float>(0); p.y = pr.at<float>(1); p.z = pr.at<float>(2);
//        }
//
//        // 累乘变换矩阵 (注意顺序：T_new = T_step * T_old)
//        accum_T = T_step * accum_T;
//    }
//
//    // 打印计算出的微调偏移量
//    std::cout << "   [ICP] Offset: x=" << accum_T.at<float>(0, 3) * 1000 << "mm, y="
//        << accum_T.at<float>(1, 3) * 1000 << "mm" << std::endl;
//
//    return accum_T;
//}
//
//// 获取稀疏点云 (带预处理变换 + 深度过滤)
//std::vector<cv::Point3f> getSparseCloud(const cv::Mat& depth, const DeviceParams& p, const cv::Mat& init_trans) {
//    std::vector<cv::Point3f> cloud;
//    int step = 8; // 采样步长
//    float m[3][4];
//    for (int r = 0; r < 3; r++) for (int c = 0; c < 4; c++) m[r][c] = init_trans.at<float>(r, c);
//
//    for (int v = 0; v < depth.rows; v += step) {
//        for (int u = 0; u < depth.cols; u += step) {
//            uint16_t d = depth.at<uint16_t>(v, u);
//
//            // [关键] 深度过滤：只取 400mm 到 2000mm
//            if (d < 400 || d > 2000) continue;
//
//            float z = d * p.scale; // 转为米
//            float x = (u - p.cx) * z / p.fx;
//            float y = (v - p.cy) * z / p.fy;
//
//            // 应用初始变换
//            float x_out = m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3];
//            float y_out = m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3];
//            float z_out = m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3];
//            cloud.push_back(cv::Point3f(x_out, y_out, z_out));
//        }
//    }
//    return cloud;
//}
//
//// -----------------------------------------------------------
//// 修改版：纯 ICP 校准逻辑
//// -----------------------------------------------------------
//void performAutoCalibration(const std::vector<cv::Mat>& depths) {
//    if (g_is_calibrated) return;
//    std::cout << ">>> [AutoAlign] Start..." << std::endl;
//    std::cout << ">>> [Mode] Rigid ICP (Trust Hardcoded + ICP Fine-tune)" << std::endl;
//
//    DeviceParams p_m = getParams(SN_MASTER);
//    DeviceParams p_s1 = getParams(SN_SLAVE_1);
//    DeviceParams p_s2 = getParams(SN_SLAVE_2);
//
//    // 1. 获取 master 基准点云
//    auto cloud_m = getSparseCloud(depths[0], p_m, cv::Mat::eye(4, 4, CV_32F));
//
//    // 2. 获取 slave 1 初始点云 (应用硬编码参数)
//    auto cloud_s1 = getSparseCloud(depths[1], p_s1, getBaseMatrix(SN_SLAVE_1));
//
//    // 3. 获取 slave 2 初始点云
//    auto cloud_s2 = getSparseCloud(depths[2], p_s2, getBaseMatrix(SN_SLAVE_2));
//
//    // 4. 运行 ICP
//    if (cloud_m.size() > 500 && cloud_s1.size() > 500) {
//        std::cout << ">>> Aligning Slave1 -> Master..." << std::endl;
//        g_correction_s1 = runRigidICP(cloud_s1, cloud_m);
//    }
//    else {
//        std::cout << ">>> [WARN] Not enough points for S1!" << std::endl;
//    }
//
//    if (cloud_m.size() > 500 && cloud_s2.size() > 500) {
//        std::cout << ">>> Aligning Slave2 -> Master..." << std::endl;
//        g_correction_s2 = runRigidICP(cloud_s2, cloud_m);
//    }
//    else {
//        std::cout << ">>> [WARN] Not enough points for S2!" << std::endl;
//    }
//
//    g_is_calibrated = true;
//    std::cout << ">>> Calibration Done." << std::endl;
//}
//
//void writePLY(const std::string& filename, const cv::Mat& depth, const cv::Mat& color, const cv::Mat& transform, const DeviceParams& p) {
//    std::ofstream out(filename);
//    if (!out.is_open()) return;
//
//    int width = depth.cols;
//    int height = depth.rows;
//    const uint16_t* depthData = (const uint16_t*)depth.data;
//    cv::Mat resizedColor;
//    if (!color.empty()) cv::resize(color, resizedColor, cv::Size(width, height));
//
//    float m[3][4];
//    for (int r = 0; r < 3; r++) for (int c = 0; c < 4; c++) m[r][c] = transform.at<float>(r, c);
//
//    std::vector<std::string> lines;
//    lines.reserve(height * width / 2); // 预分配内存加速
//
//    for (int v = 0; v < height; v++) {
//        for (int u = 0; u < width; u++) {
//            uint16_t d = depthData[v * width + u];
//            if (d == 0 || d >= 10000) continue;
//            // 深度转米
//            float z_local = d * p.scale;
//            float x_local = (u - p.cx) * z_local / p.fx;
//            float y_local = (v - p.cy) * z_local / p.fy;
//
//            // 应用变换
//            float x_out = m[0][0] * x_local + m[0][1] * y_local + m[0][2] * z_local + m[0][3];
//            float y_out = m[1][0] * x_local + m[1][1] * y_local + m[1][2] * z_local + m[1][3];
//            float z_out = m[2][0] * x_local + m[2][1] * y_local + m[2][2] * z_local + m[2][3];
//
//            // 翻转 Y 和 Z
//            y_out = -y_out; z_out = -z_out;
//
//            std::stringstream ss;
//            ss << x_out << " " << y_out << " " << z_out;
//            if (!resizedColor.empty()) {
//                cv::Vec3b px = resizedColor.at<cv::Vec3b>(v, u);
//                ss << " " << (int)px[2] << " " << (int)px[1] << " " << (int)px[0];
//            }
//            ss << "\n";
//            lines.push_back(ss.str());
//        }
//    }
//    out << "ply\nformat ascii 1.0\nelement vertex " << lines.size() << "\n";
//    out << "property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
//    for (auto& l : lines) out << l;
//    out.close();
//}
//
//int main() {
//    // ---------------------------------------------------------
//    // 1. 扫描文件夹
//    // ---------------------------------------------------------
//    struct _finddata_t fileinfo;
//    std::vector<std::string> subdirs;
//
//    if (_access(DATA_ROOT.c_str(), 0) == -1) {
//        std::cerr << "[Error] Cannot find 'data' directory!" << std::endl;
//        std::cin.get();
//        return -1;
//    }
//
//    intptr_t hFile = _findfirst((DATA_ROOT + "/*").c_str(), &fileinfo);
//    if (hFile != -1) {
//        do {
//            if ((fileinfo.attrib & _A_SUBDIR) && strcmp(fileinfo.name, ".") != 0 && strcmp(fileinfo.name, "..") != 0) {
//                subdirs.push_back(DATA_ROOT + "/" + fileinfo.name);
//            }
//        } while (_findnext(hFile, &fileinfo) == 0);
//        _findclose(hFile);
//    }
//
//    std::string path_m, path_s1, path_s2;
//    for (const auto& p : subdirs) {
//        // 将路径转为大写比较，防止大小写不匹配
//        std::string p_upper = p;
//        for (auto& c : p_upper) c = toupper(c);
//
//        std::string sn_m_upper = SN_MASTER; for (auto& c : sn_m_upper) c = toupper(c);
//        std::string sn_s1_upper = SN_SLAVE_1; for (auto& c : sn_s1_upper) c = toupper(c);
//        std::string sn_s2_upper = SN_SLAVE_2; for (auto& c : sn_s2_upper) c = toupper(c);
//
//        if (p_upper.find(sn_m_upper) != std::string::npos) path_m = p;
//        if (p_upper.find(sn_s1_upper) != std::string::npos) path_s1 = p;
//        if (p_upper.find(sn_s2_upper) != std::string::npos) path_s2 = p;
//    }
//
//    if (path_m.empty() || path_s1.empty() || path_s2.empty()) {
//        std::cerr << "[Error] SN mismatch. Please check folders." << std::endl;
//        std::cin.get();
//        return -1;
//    }
//
//    std::cout << "Data located:" << std::endl;
//    std::cout << "M : " << path_m << std::endl;
//    std::cout << "S1: " << path_s1 << std::endl;
//    std::cout << "S2: " << path_s2 << std::endl;
//
//    // ---------------------------------------------------------
//    // 2. 预读取第一帧进行纯 ICP 计算
//    // ---------------------------------------------------------
//    {
//        std::vector<std::string> fm_d, fs1_d, fs2_d;
//        try {
//            cv::glob(path_m + "/depth/*.png", fm_d);
//            cv::glob(path_s1 + "/depth/*.png", fs1_d);
//            cv::glob(path_s2 + "/depth/*.png", fs2_d);
//        }
//        catch (...) {}
//
//        if (!fm_d.empty() && !fs1_d.empty() && !fs2_d.empty()) {
//            std::vector<cv::Mat> d_imgs;
//            d_imgs.push_back(cv::imread(fm_d[0], cv::IMREAD_UNCHANGED));
//            d_imgs.push_back(cv::imread(fs1_d[0], cv::IMREAD_UNCHANGED));
//            d_imgs.push_back(cv::imread(fs2_d[0], cv::IMREAD_UNCHANGED));
//
//            // 直接开始 ICP
//            performAutoCalibration(d_imgs);
//        }
//        else {
//            std::cerr << "[Error] No images found!" << std::endl;
//            return -1;
//        }
//    }
//
//    // ---------------------------------------------------------
//    // 3. 批量处理并应用 ICP 修正
//    // ---------------------------------------------------------
//    std::vector<std::string> paths = { path_m, path_s1, path_s2 };
//    std::vector<std::string> sns = { SN_MASTER, SN_SLAVE_1, SN_SLAVE_2 };
//
//    for (int i = 0; i < 3; i++) {
//        std::string sn = sns[i];
//        std::cout << ">>> Processing: " << sn << std::endl;
//
//        // 最终矩阵 = ICP修正 * 预设矩阵
//        cv::Mat final_T = getBaseMatrix(sn);
//        if (sn == SN_SLAVE_1) final_T = g_correction_s1 * final_T;
//        if (sn == SN_SLAVE_2) final_T = g_correction_s2 * final_T;
//
//        DeviceParams params = getParams(sn);
//        std::string pcdDir = paths[i] + "/pointcloud_calibrated";
//        _mkdir(pcdDir.c_str());
//
//        std::vector<std::string> files;
//        cv::glob(paths[i] + "/depth/*.png", files);
//
//        int count = 0;
//        for (size_t k = 0; k < files.size(); k++) {
//            if (k % SKIP_STEP != 0) continue;
//            std::string depthPath = files[k];
//            std::string filename = depthPath.substr(depthPath.find_last_of("/\\") + 1);
//            std::string rawName = filename.substr(0, filename.find_last_of("."));
//
//            cv::Mat depth = cv::imread(depthPath, cv::IMREAD_UNCHANGED);
//            cv::Mat color = cv::imread(paths[i] + "/color/" + rawName + ".jpg");
//
//            if (depth.empty()) continue;
//
//            writePLY(pcdDir + "/" + rawName + ".ply", depth, color, final_T, params);
//            count++;
//            if (count % 10 == 0) std::cout << "." << std::flush;
//        }
//        std::cout << " (" << count << " frames)" << std::endl;
//    }
//
//    std::cout << "All Done." << std::endl;
//    std::cin.get();
//    return 0;
//}


//#include <opencv2/opencv.hpp>
//#include <iostream>
//#include <vector>
//#include <string>
//#include <io.h> 
//
//// ================== 配置区 ==================
//const std::string SN_MASTER = "CL87B53001A";
//const std::string SN_SLAVE_1 = "CL87B53003Z";
//const std::string SN_SLAVE_2 = "CL87B53003T";
//const std::string DATA_ROOT = "data";
//
//// 选一张标定板离得近一点、看得清的图 (比如第 50 帧)
//const int CALIB_FRAME_IDX = 50;
//// ===========================================
//
//struct DeviceParams {
//    float fx, fy, cx, cy, scale;
//};
//
//DeviceParams getParams(std::string sn) {
//    DeviceParams p;
//    // 默认参数
//    p.fx = 366.0f; p.fy = 366.0f; p.cx = 320.0f; p.cy = 288.0f; p.scale = 0.001f;
//
//    // 填入你之前的精确内参
//    if (sn == SN_MASTER) {
//        p.fx = 504.116f; p.fy = 504.087f; p.cx = 325.858f; p.cy = 336.21f;
//    }
//    else if (sn == SN_SLAVE_1) {
//        p.fx = 504.139f; p.fy = 504.173f; p.cx = 325.254f; p.cy = 341.729f;
//    }
//    else if (sn == SN_SLAVE_2) {
//        p.fx = 505.482f; p.fy = 505.44f; p.cx = 331.58f; p.cy = 341.356f;
//    }
//    return p;
//}
//
//// 鼠标回调数据结构
//struct MouseData {
//    std::string winName;
//    cv::Mat imgDisplay;
//    cv::Mat depthRaw;
//    DeviceParams params;
//    std::vector<cv::Point3f> points3D;
//};
//
//// 智能搜寻有效深度 (螺旋搜索)
//uint16_t findValidDepth(const cv::Mat& depth, int x, int y, int radius, int& outX, int& outY) {
//    if (x >= 0 && x < depth.cols && y >= 0 && y < depth.rows) {
//        uint16_t d = depth.at<uint16_t>(y, x);
//        if (d > 0) { outX = x; outY = y; return d; }
//    }
//
//    // 如果当前点无效，向周围搜索
//    for (int r = 1; r <= radius; r++) {
//        for (int i = -r; i <= r; i++) {
//            for (int j = -r; j <= r; j++) {
//                int nx = x + i;
//                int ny = y + j;
//                if (nx >= 0 && nx < depth.cols && ny >= 0 && ny < depth.rows) {
//                    uint16_t d = depth.at<uint16_t>(ny, nx);
//                    if (d > 0) {
//                        outX = nx; outY = ny;
//                        return d; // 找到最近的有效点
//                    }
//                }
//            }
//        }
//    }
//    return 0; // 真的找不到
//}
//
//// 鼠标回调函数
//void onMouse(int event, int x, int y, int flags, void* userdata) {
//    if (event != cv::EVENT_LBUTTONDOWN) return;
//
//    MouseData* data = (MouseData*)userdata;
//
//    // 1. 智能查找有效深度 (半径10像素)
//    int validX = x, validY = y;
//    uint16_t d = findValidDepth(data->depthRaw, x, y, 10, validX, validY);
//
//    if (d == 0) {
//        std::cout << " [Error] 此处全是黑洞，无法吸附！请换个位置点。" << std::endl;
//        return;
//    }
//
//    // 2. 计算 3D 坐标
//    float z = d * data->params.scale;
//    float px = (validX - data->params.cx) * z / data->params.fx;
//    float py = (validY - data->params.cy) * z / data->params.fy;
//    data->points3D.push_back(cv::Point3f(px, py, z));
//
//    // 3. 视觉反馈
//    // 画一个十字叉
//    cv::drawMarker(data->imgDisplay, cv::Point(validX, validY), cv::Scalar(0, 0, 255), cv::MARKER_CROSS, 10, 2);
//    // 标序号
//    std::string label = std::to_string(data->points3D.size());
//    cv::putText(data->imgDisplay, label, cv::Point(validX + 5, validY - 5), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 255), 2);
//
//    cv::imshow(data->winName, data->imgDisplay);
//
//    std::cout << " -> 选中点 " << label << " (吸附到: " << validX << "," << validY << ") "
//        << "深度: " << d << "mm | 3D坐标: [" << px << ", " << py << ", " << z << "]" << std::endl;
//}
//
//// 交互式选点主函数
//std::vector<cv::Point3f> interactPick(const std::string& winName, const cv::Mat& depthMap, const cv::Mat& colorMap, const DeviceParams& p) {
//    // 准备显示图像 (深度图伪彩色化)
//    cv::Mat normDepth, renderDepth;
//    cv::normalize(depthMap, normDepth, 0, 255, cv::NORM_MINMAX, CV_8U);
//    cv::applyColorMap(normDepth, renderDepth, cv::COLORMAP_JET);
//
//    // 如果有彩色图，拼在一起显示
//    cv::Mat finalShow;
//    if (!colorMap.empty()) {
//        cv::Mat resizedColor;
//        cv::resize(colorMap, resizedColor, renderDepth.size());
//        cv::hconcat(resizedColor, renderDepth, finalShow); // 左边彩色，右边深度
//    }
//    else {
//        finalShow = renderDepth;
//    }
//
//    MouseData data;
//    data.winName = winName;
//    data.imgDisplay = finalShow.clone();
//    data.depthRaw = depthMap;
//    data.params = p;
//
//    cv::namedWindow(winName);
//    // 注意：因为拼接了图像，鼠标坐标需要处理。
//    // 为了简单，我们只允许用户点击右半部分的深度图区域。
//    // 如果用户点左边，我们很难映射，所以我们这里简化逻辑：
//    // 只显示深度图，但让用户看着另外弹出的彩色图窗口做参考。
//
//    // --- 修正策略：双窗口显示 ---
//    cv::imshow("Reference RGB (仅供参考，不要点我)", colorMap.empty() ? cv::Mat::zeros(400, 400, CV_8UC3) : colorMap);
//    cv::imshow(winName, renderDepth); // 这里的回调只绑定深度图窗口
//
//    // 重新绑定数据到深度图窗口
//    data.imgDisplay = renderDepth.clone(); // 仅深度图
//    cv::setMouseCallback(winName, onMouse, &data);
//
//    std::cout << "\n--------------------------------------------------" << std::endl;
//    std::cout << "请在 [" << winName << "] (彩色热力图) 上点击角点。" << std::endl;
//    std::cout << "参考旁边的 RGB 窗口来确认位置。" << std::endl;
//    std::cout << ">>> 即使点到黑洞，程序也会自动吸附到最近的有效点！" << std::endl;
//    std::cout << "点完 3-4 个点后，按【任意键】完成。" << std::endl;
//    std::cout << "--------------------------------------------------" << std::endl;
//
//    cv::waitKey(0);
//    cv::destroyWindow(winName);
//    cv::destroyWindow("Reference RGB (仅供参考，不要点我)");
//
//    return data.points3D;
//}
//
//// SVD 求解刚体变换
//cv::Mat solveRigidTransform(const std::vector<cv::Point3f>& src, const std::vector<cv::Point3f>& dst) {
//    if (src.size() < 3 || src.size() != dst.size()) {
//        std::cerr << "[Error] 点数不足或不匹配！" << std::endl;
//        return cv::Mat::eye(4, 4, CV_32F);
//    }
//
//    cv::Point3f c_src(0, 0, 0), c_dst(0, 0, 0);
//    for (size_t i = 0; i < src.size(); i++) { c_src += src[i]; c_dst += dst[i]; }
//    c_src *= 1.0 / src.size(); c_dst *= 1.0 / dst.size();
//
//    cv::Mat X = cv::Mat::zeros(3, (int)src.size(), CV_64F);
//    cv::Mat Y = cv::Mat::zeros(3, (int)dst.size(), CV_64F);
//    for (size_t i = 0; i < src.size(); i++) {
//        X.at<double>(0, i) = src[i].x - c_src.x; X.at<double>(1, i) = src[i].y - c_src.y; X.at<double>(2, i) = src[i].z - c_src.z;
//        Y.at<double>(0, i) = dst[i].x - c_dst.x; Y.at<double>(1, i) = dst[i].y - c_dst.y; Y.at<double>(2, i) = dst[i].z - c_dst.z;
//    }
//
//    cv::Mat H = X * Y.t();
//    cv::Mat W, U, Vt;
//    cv::SVDecomp(H, W, U, Vt);
//    cv::Mat R = Vt.t() * U.t();
//    if (cv::determinant(R) < 0) { Vt.row(2) *= -1; R = Vt.t() * U.t(); }
//
//    cv::Mat t_vec = (cv::Mat_<double>(3, 1) << c_dst.x, c_dst.y, c_dst.z) - R * (cv::Mat_<double>(3, 1) << c_src.x, c_src.y, c_src.z);
//    cv::Mat T_final = cv::Mat::eye(4, 4, CV_32F);
//    R.convertTo(T_final(cv::Rect(0, 0, 3, 3)), CV_32F);
//    t_vec.convertTo(T_final(cv::Rect(3, 0, 1, 3)), CV_32F);
//    return T_final;
//}
//
//void printMatCode(const std::string& name, const cv::Mat& M) {
//    std::cout << "\n// >>>>>> 复制以下代码 >>>>>>" << std::endl;
//    std::cout << name << " = (cv::Mat_<float>(4, 4) << " << std::endl;
//    for (int r = 0; r < 4; r++) {
//        std::cout << "    ";
//        for (int c = 0; c < 4; c++) {
//            printf("%.8ff", M.at<float>(r, c));
//            if (r != 3 || c != 3) std::cout << ", ";
//        }
//        std::cout << std::endl;
//    }
//    std::cout << ");" << std::endl;
//    std::cout << "// <<<<<<<<<<<<<<<<<<<<<<<<" << std::endl;
//}
//
//int main() {
//    struct _finddata_t fileinfo;
//    std::vector<std::string> subdirs;
//    intptr_t hFile = _findfirst((DATA_ROOT + "/*").c_str(), &fileinfo);
//    if (hFile != -1) {
//        do { if ((fileinfo.attrib & _A_SUBDIR) && strcmp(fileinfo.name, ".") != 0 && strcmp(fileinfo.name, "..") != 0) subdirs.push_back(DATA_ROOT + "/" + fileinfo.name); } while (_findnext(hFile, &fileinfo) == 0);
//        _findclose(hFile);
//    }
//
//    std::string path_m, path_s1, path_s2;
//    for (auto& p : subdirs) {
//        std::string upper = p; for (auto& c : upper) c = toupper(c);
//        if (upper.find(SN_MASTER) != std::string::npos) path_m = p;
//        else if (upper.find(SN_SLAVE_1) != std::string::npos) path_s1 = p;
//        else if (upper.find(SN_SLAVE_2) != std::string::npos) path_s2 = p;
//    }
//
//    if (path_m.empty() || path_s1.empty() || path_s2.empty()) {
//        std::cerr << "[Error] 找不到对应的文件夹！" << std::endl; return -1;
//    }
//
//    // 读取指定帧
//    std::vector<std::string> fm_d, fs1_d, fs2_d;
//    cv::glob(path_m + "/depth/*.png", fm_d);
//    cv::glob(path_s1 + "/depth/*.png", fs1_d);
//    cv::glob(path_s2 + "/depth/*.png", fs2_d);
//
//    int idx = CALIB_FRAME_IDX;
//    if (idx >= fm_d.size()) idx = 0;
//
//    // 读取深度图和对应的彩色图（如果存在）
//    std::string name_m = fm_d[idx].substr(fm_d[idx].find_last_of("/\\") + 1); name_m = name_m.substr(0, name_m.find_last_of("."));
//    std::string name_s1 = fs1_d[idx].substr(fs1_d[idx].find_last_of("/\\") + 1); name_s1 = name_s1.substr(0, name_s1.find_last_of("."));
//    std::string name_s2 = fs2_d[idx].substr(fs2_d[idx].find_last_of("/\\") + 1); name_s2 = name_s2.substr(0, name_s2.find_last_of("."));
//
//    cv::Mat d_m = cv::imread(fm_d[idx], cv::IMREAD_UNCHANGED);
//    cv::Mat c_m = cv::imread(path_m + "/color/" + name_m + ".jpg");
//
//    cv::Mat d_s1 = cv::imread(fs1_d[idx], cv::IMREAD_UNCHANGED);
//    cv::Mat c_s1 = cv::imread(path_s1 + "/color/" + name_s1 + ".jpg");
//
//    cv::Mat d_s2 = cv::imread(fs2_d[idx], cv::IMREAD_UNCHANGED);
//    cv::Mat c_s2 = cv::imread(path_s2 + "/color/" + name_s2 + ".jpg");
//
//    std::cout << ">>> 已加载第 " << idx << " 帧。" << std::endl;
//
//    // Master
//    auto pts_m = interactPick("Master [Depth]", d_m, c_m, getParams(SN_MASTER));
//    if (pts_m.size() < 3) return -1;
//
//    // Slave 1
//    auto pts_s1 = interactPick("Slave 1 [Depth]", d_s1, c_s1, getParams(SN_SLAVE_1));
//    if (pts_s1.size() == pts_m.size()) printMatCode("g_correction_s1", solveRigidTransform(pts_s1, pts_m));
//    else std::cerr << "点数不匹配！" << std::endl;
//
//    // Slave 2
//    auto pts_s2 = interactPick("Slave 2 [Depth]", d_s2, c_s2, getParams(SN_SLAVE_2));
//    if (pts_s2.size() == pts_m.size()) printMatCode("g_correction_s2", solveRigidTransform(pts_s2, pts_m));
//    else std::cerr << "点数不匹配！" << std::endl;
//
//    return 0;
//}
/**
 * Orbbec Femto Bolt - 终极融合版 (多帧平均 + 500次迭代)
 * * 核心逻辑：
 * 1. [多帧采样] 不再只看第50帧，而是每隔 N 帧就计算一次 ICP。
 * 2. [矩阵平均] 收集所有计算出的微调矩阵，计算数学平均值，消除随机误差。
 * 3. [超级迭代] ICP 迭代次数增加到 500，死磕精度。
 */

#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <io.h>       
#include <direct.h>   

 // ================== 用户配置区 ==================
const std::string SN_MASTER = "CL87B53001A";
const std::string SN_SLAVE_1 = "CL87B53003Z";
const std::string SN_SLAVE_2 = "CL87B53003T";
const std::string DATA_ROOT = "data";
const int SKIP_STEP = 1; // 采样步长，1为逐帧生成
// ===========================================

struct DeviceParams { float fx, fy, cx, cy, scale; };

// 核心：纯正的深度相机 IR 镜头内参 (D2C 关闭后，完美匹配！)
DeviceParams getParams(std::string sn) {
    DeviceParams p;
    if (sn == SN_MASTER) {
        p.fx = 504.116f; p.fy = 504.087f; p.cx = 325.858f; p.cy = 336.21f; p.scale = 0.001f;
    }
    else if (sn == SN_SLAVE_1) {
        p.fx = 504.139f; p.fy = 504.173f; p.cx = 325.254f; p.cy = 341.729f; p.scale = 0.001f;
    }
    else if (sn == SN_SLAVE_2) {
        p.fx = 505.482f; p.fy = 505.44f; p.cx = 331.58f; p.cy = 341.356f; p.scale = 0.001f;
    }
    else {
        p.fx = 366.0f; p.fy = 366.0f; p.cx = 320.0f; p.cy = 288.0f; p.scale = 0.001f;
    }
    return p;
}

// 核心：只做纯粹的内参反投影，不加任何旋转和平移
void writeRawPCDBinary(const std::string& filename, const cv::Mat& depth, const DeviceParams& p) {
    std::ofstream out(filename, std::ios::binary);
    if (!out.is_open()) return;

    int width = depth.cols;
    int height = depth.rows;
    const uint16_t* depthData = (const uint16_t*)depth.data;

    std::vector<float> points;
    points.reserve(width * height * 3);

    for (int v = 0; v < height; v++) {
        for (int u = 0; u < width; u++) {
            uint16_t d = depthData[v * width + u];
            // 过滤无效点，放宽到 8 米，保证背景和远处的轮廓不被误杀
            if (d == 0 || d >= 8000) continue;

            float z = d * p.scale;
            float x = (u - p.cx) * z / p.fx;
            float y = (v - p.cy) * z / p.fy;

            // 纯原始坐标，直接输出
            points.push_back(x);
            points.push_back(y);
            points.push_back(z);
        }
    }

    std::string header = "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH " + std::to_string((unsigned long long)(points.size() / 3)) + "\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS " + std::to_string((unsigned long long)(points.size() / 3)) + "\nDATA binary\n";
    out.write(header.c_str(), header.size());
    out.write(reinterpret_cast<const char*>(points.data()), static_cast<std::streamsize>(points.size() * sizeof(float)));
    out.close();
}

int main() {
    // 1. 扫描 data 文件夹
    struct _finddata_t fileinfo;
    std::vector<std::string> subdirs;
    if (_access(DATA_ROOT.c_str(), 0) == -1) {
        std::cerr << "未找到 data 文件夹!" << std::endl;
        return -1;
    }

    intptr_t hFile = _findfirst((DATA_ROOT + "/*").c_str(), &fileinfo);
    if (hFile != -1) {
        do {
            if ((fileinfo.attrib & _A_SUBDIR) && strcmp(fileinfo.name, ".") != 0 && strcmp(fileinfo.name, "..") != 0) {
                subdirs.push_back(DATA_ROOT + "/" + fileinfo.name);
            }
        } while (_findnext(hFile, &fileinfo) == 0);
        _findclose(hFile);
    }

    std::vector<std::string> paths;
    std::vector<std::string> sns = { SN_MASTER, SN_SLAVE_1, SN_SLAVE_2 };

    for (const auto& sn : sns) {
        std::string matched_path = "";
        for (const auto& p : subdirs) {
            std::string upper = p; for (auto& c : upper) c = toupper(c);
            if (upper.find(sn) != std::string::npos) { matched_path = p; break; }
        }
        paths.push_back(matched_path);
    }

    std::cout << ">>> 正在批量生成最纯净的原始点云 (无旋转形变)..." << std::endl;

    // 2. 批量处理深度图
    for (int i = 0; i < 3; i++) {
        if (paths[i].empty()) continue;

        std::string sn = sns[i];
        DeviceParams params = getParams(sn);

        // 文件夹命名为 raw_pointcloud
        std::string pcdDir = paths[i] + "/raw_pointcloud";
        _mkdir(pcdDir.c_str());

        std::vector<std::string> files;
        cv::glob(paths[i] + "/depth/*.png", files);

#pragma omp parallel for 
        for (int k = 0; k < (int)files.size(); k++) {
            if (k % SKIP_STEP != 0) continue;
            std::string depthPath = files[k];
            std::string rawName = depthPath.substr(depthPath.find_last_of("/\\") + 1);
            rawName = rawName.substr(0, rawName.find_last_of("."));

            cv::Mat depth = cv::imread(depthPath, cv::IMREAD_UNCHANGED);
            if (depth.empty()) continue;

            writeRawPCDBinary(pcdDir + "/" + rawName + ".pcd", depth, params);
        }
        std::cout << sn << " 完成! 保存在 /raw_pointcloud" << std::endl;
    }

    std::cout << "所有原始点云生成完毕！您可以开始在 CloudCompare 里进行无畸变配准了。" << std::endl;
    return 0;
}