#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Options {
    fs::path input;
    fs::path output;
    fs::path exampleBin = R"(E:\Orbbec\OrbbecSDK_C_C++_v1.10.27_20250925_0549823cb_win_x64_release\Example\bin)";
    fs::path skeletonBin = R"(E:\Orbbec\pig_skeleton_cpp\build\Release)";
    fs::path scriptsDir = R"(E:\Orbbec\pig_skeleton_cpp\scripts)";
    std::string skeletonMethod = "curve";
    double segmentAlpha = 0.333333;
    double sourceVoxel = 0.008;
    int cgalIterations = 4;
    double cgalFacet = 0.035;
    double cgalHoleDiag = 1.20;
    int cgalHoleEdges = 20000;
    double cgalDensity = 2.0;
};

static std::string q(const fs::path& p) {
    return "\"" + p.string() + "\"";
}

static std::string qstr(const std::string& s) {
    return "\"" + s + "\"";
}

static bool startsWith(const std::string& s, const std::string& prefix) {
    return s.rfind(prefix, 0) == 0;
}

static void usage() {
    std::cout
        << "Usage:\n"
        << "  pig_full_pipeline.exe <input.pcd> [output_dir] [options]\n\n"
        << "Options:\n"
        << "  --example-bin <dir>       Folder containing PigPartSegment.exe and CGALScaleSpaceCompletion.exe\n"
        << "  --skeleton-bin <dir>      Folder containing pig_skeleton_l1_median.exe\n"
        << "  --scripts-dir <dir>       Folder containing score/make_quality_report Python scripts\n"
        << "  --method <curve|slice|paper-l1|l1>  Skeleton method, default curve\n"
        << "  --source-voxel <m>        Skeleton source voxel, default 0.008\n"
        << "  --alpha <v>               Leg slice alpha for PigPartSegment, default 0.333333\n"
        << "  --cgal <iter> <facet> <hole_diag> <hole_edges> <density>\n";
}

static bool parseArgs(int argc, char** argv, Options& opt) {
    if (argc < 2) {
        usage();
        return false;
    }
    opt.input = argv[1];
    int i = 2;
    if (i < argc && !startsWith(argv[i], "--")) {
        opt.output = argv[i++];
    }
    while (i < argc) {
        const std::string a = argv[i++];
        auto need = [&](const std::string& name) -> std::string {
            if (i >= argc) throw std::runtime_error("Missing value for " + name);
            return argv[i++];
        };
        if (a == "--help" || a == "-h") {
            usage();
            std::exit(0);
        } else if (a == "--example-bin") {
            opt.exampleBin = need(a);
        } else if (a == "--skeleton-bin") {
            opt.skeletonBin = need(a);
        } else if (a == "--scripts-dir") {
            opt.scriptsDir = need(a);
        } else if (a == "--method") {
            opt.skeletonMethod = need(a);
        } else if (a == "--source-voxel") {
            opt.sourceVoxel = std::atof(need(a).c_str());
        } else if (a == "--alpha") {
            opt.segmentAlpha = std::atof(need(a).c_str());
        } else if (a == "--cgal") {
            if (i + 4 >= argc) throw std::runtime_error("--cgal needs 5 values");
            opt.cgalIterations = std::atoi(argv[i++]);
            opt.cgalFacet = std::atof(argv[i++]);
            opt.cgalHoleDiag = std::atof(argv[i++]);
            opt.cgalHoleEdges = std::atoi(argv[i++]);
            opt.cgalDensity = std::atof(argv[i++]);
        } else {
            throw std::runtime_error("Unknown option: " + a);
        }
    }
    if (opt.output.empty()) {
        opt.output = opt.input.parent_path() / (opt.input.stem().string() + "_full_pipeline");
    }
    return true;
}

static int runCommand(const std::string& name, const std::string& command, std::ofstream& log) {
    std::cout << "\n[Run] " << name << "\n";
    std::cout << command << "\n";
    log << "\n[Run] " << name << "\n" << command << "\n";
    log.flush();
    const std::string wrapped = "cmd /S /C \"" + command + "\"";
    const int rc = std::system(wrapped.c_str());
    log << "[Exit] " << rc << "\n";
    log.flush();
    if (rc != 0) std::cerr << "[Warn] Step failed: " << name << " rc=" << rc << "\n";
    return rc;
}

static bool pcdAsciiToTxt(const fs::path& pcd, const fs::path& txt) {
    std::ifstream in(pcd);
    if (!in) {
        std::cerr << "[Error] Cannot open PCD for txt conversion: " << pcd << "\n";
        return false;
    }
    fs::create_directories(txt.parent_path());
    std::ofstream out(txt);
    if (!out) {
        std::cerr << "[Error] Cannot create txt: " << txt << "\n";
        return false;
    }
    std::string line;
    bool data = false;
    out << std::fixed << std::setprecision(8);
    while (std::getline(in, line)) {
        if (!data) {
            if (startsWith(line, "DATA")) {
                if (line.find("ascii") == std::string::npos) {
                    std::cerr << "[Error] Only ascii PCD can be converted by this bridge: " << pcd << "\n";
                    return false;
                }
                data = true;
            }
            continue;
        }
        if (line.empty()) continue;
        std::istringstream iss(line);
        double x = 0.0, y = 0.0, z = 0.0;
        if (iss >> x >> y >> z) out << x << ' ' << y << ' ' << z << '\n';
    }
    return true;
}

static bool copyTextFile(const fs::path& src, const fs::path& dst) {
    if (!fs::exists(src)) return false;
    fs::create_directories(dst.parent_path());
    fs::copy_file(src, dst, fs::copy_options::overwrite_existing);
    return true;
}

int main(int argc, char** argv) {
    Options opt;
    try {
        if (!parseArgs(argc, argv, opt)) return 2;
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << "\n";
        return 2;
    }

    const fs::path partExe = opt.exampleBin / "PigPartSegment.exe";
    const fs::path cgalExe = opt.exampleBin / "CGALScaleSpaceCompletion.exe";
    const fs::path skelExe = opt.skeletonBin / "pig_skeleton_l1_median.exe";
    const fs::path poseScript = opt.scriptsDir / "score_trunk_pose_features.py";
    const fs::path qualityScript = opt.scriptsDir / "make_quality_report.py";

    for (const auto& p : {partExe, cgalExe, skelExe, poseScript, qualityScript}) {
        if (!fs::exists(p)) {
            std::cerr << "[Error] Required tool/script not found: " << p << "\n";
            return 3;
        }
    }

    fs::create_directories(opt.output);
    std::ofstream log(opt.output / "pipeline_log.txt", std::ios::out | std::ios::trunc);
    log << "input: " << opt.input.string() << "\n";
    log << "output: " << opt.output.string() << "\n";

    const std::string stem = opt.input.stem().string();
    const fs::path partsDir = opt.output / "01_parts";
    const fs::path bridgeDir = opt.output / "02_bridge_txt";
    const fs::path skeletonDir = opt.output / "03_skeleton";
    const fs::path scoreDir = opt.output / "04_score";
    const fs::path completionDir = opt.output / "05_completion";
    fs::create_directories(partsDir);
    fs::create_directories(bridgeDir / "1");
    fs::create_directories(skeletonDir);
    fs::create_directories(scoreDir);
    fs::create_directories(completionDir);

    std::ostringstream seg;
    seg << q(partExe) << ' ' << q(opt.input)
        << " --out-dir " << q(partsDir)
        << " --alpha " << opt.segmentAlpha
        << " --axis z";
    const int segRc = runCommand("1. PigPartSegment leg/trunk split", seg.str(), log);

    const fs::path trunkPcd = partsDir / (stem + "_trunk.pcd");
    const fs::path trunkTxt = bridgeDir / "1" / "1.txt";
    if (!pcdAsciiToTxt(trunkPcd, trunkTxt)) {
        std::cerr << "[Error] Failed to convert trunk PCD to skeleton txt.\n";
        return 4;
    }
    copyTextFile(trunkTxt, bridgeDir / (stem + "_trunk.txt"));

    std::ostringstream skel;
    skel << q(skelExe)
         << " --input " << q(trunkTxt)
         << " --output " << q(skeletonDir)
         << " --method " << qstr(opt.skeletonMethod)
         << " --source-voxel " << opt.sourceVoxel
         << " --seed-voxel 0.04"
         << " --iterations 30"
         << " --radius-scale 2.5"
         << " --max-seeds 1000";
    const int skelRc = runCommand("2. Skeleton extraction on trunk", skel.str(), log);

    const fs::path skelFile = skeletonDir / "1_skeleton.txt";
    const fs::path jointsFile = skeletonDir / "1_joints22.txt";
    copyTextFile(skelFile, opt.output / (stem + "_trunk_skeleton.txt"));
    copyTextFile(jointsFile, opt.output / (stem + "_joints22.txt"));

    std::ostringstream pose;
    pose << "python " << q(poseScript)
         << " --skeleton-root " << q(skeletonDir)
         << " --output " << q(scoreDir / "pose_scores.csv")
         << " --ids 1";
    const int poseRc = runCommand("3. Pose feature score", pose.str(), log);

    std::ostringstream quality;
    quality << "python " << q(qualityScript)
            << " --cloud-root " << q(bridgeDir)
            << " --skeleton-root " << q(skeletonDir)
            << " --output " << q(scoreDir / "quality_report");
    const int qualityRc = runCommand("4. Skeleton quality report", quality.str(), log);

    const fs::path filledOff = completionDir / (stem + "_scale_space_filled.off");
    std::ostringstream cgal;
    cgal << q(cgalExe) << ' ' << q(opt.input) << ' ' << q(filledOff) << ' '
         << opt.cgalIterations << ' '
         << opt.cgalFacet << ' '
         << opt.cgalHoleDiag << ' '
         << opt.cgalHoleEdges << ' '
         << opt.cgalDensity;
    const int cgalRc = runCommand("5. CGAL scale-space reconstruction + hole filling", cgal.str(), log);

    std::ofstream manifest(opt.output / "pipeline_manifest.txt");
    manifest << "input: " << opt.input.string() << "\n";
    manifest << "parts_dir: " << partsDir.string() << "\n";
    manifest << "segmented_ply: " << (partsDir / (stem + "_seg.ply")).string() << "\n";
    manifest << "trunk_pcd: " << trunkPcd.string() << "\n";
    for (int k = 0; k < 4; ++k) {
        manifest << "leg" << k << "_pcd: " << (partsDir / (stem + "_leg" + std::to_string(k) + ".pcd")).string() << "\n";
    }
    manifest << "trunk_txt: " << trunkTxt.string() << "\n";
    manifest << "skeleton_txt: " << skelFile.string() << "\n";
    manifest << "joints22_txt: " << jointsFile.string() << "\n";
    manifest << "pose_scores_csv: " << (scoreDir / "pose_scores.csv").string() << "\n";
    manifest << "quality_scores_csv: " << (scoreDir / "quality_report" / "skeleton_quality_scores.csv").string() << "\n";
    manifest << "quality_images_dir: " << (scoreDir / "quality_report" / "images").string() << "\n";
    manifest << "completion_off: " << filledOff.string() << "\n";
    manifest << "exit_segmentation: " << segRc << "\n";
    manifest << "exit_skeleton: " << skelRc << "\n";
    manifest << "exit_pose_score: " << poseRc << "\n";
    manifest << "exit_quality_report: " << qualityRc << "\n";
    manifest << "exit_completion: " << cgalRc << "\n";

    std::cout << "\n=== Full pig pipeline finished ===\n";
    std::cout << "Output: " << opt.output << "\n";
    std::cout << "Manifest: " << (opt.output / "pipeline_manifest.txt") << "\n";
    if (segRc || skelRc || poseRc || qualityRc || cgalRc) {
        std::cout << "[Note] Some steps returned non-zero. Check pipeline_log.txt.\n";
        return 10;
    }
    return 0;
}
