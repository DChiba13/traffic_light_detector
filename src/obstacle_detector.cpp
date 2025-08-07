#include <rclcpp/rclcpp.hpp>
#include <opencv2/opencv.hpp>
#include <ryusei/common/defs.hpp>
#include <ryusei/navi/obstacle_detector.hpp>
#include <ryusei/navi/potential.hpp>
#include <geometry_msgs/msg/quaternion.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <sensor_msgs/msg/point_cloud.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <std_srvs/srv/trigger.hpp>
// #include <ros_mercury_interfaces/msg/mercury_state_msg.hpp>
#include <ros2_rs_interfaces/msg/obstacles.hpp>
// #include <ros2_rs_miyauchi_interfaces/msg/obstacle_info_array.hpp>
#include <cv_bridge/cv_bridge.h>
#include <ament_index_cpp/get_package_share_directory.hpp>

#include <string>
#include <thread>
#include <mutex>
#include <chrono>

namespace rs = project_ryusei;
using namespace std;
using namespace std::chrono_literals;

#define TEST 1
#define DRAW_UNIT (0.01)

namespace project_ryusei
{

class ROS2ObstacleDetector : public rclcpp::Node
{
public:
  ROS2ObstacleDetector(rclcpp::NodeOptions);
  ~ROS2ObstacleDetector();
private:
  void execute();
  void onObsRangeSubscribed(geometry_msgs::msg::Point::SharedPtr msg);
  void onMinObsSubscribed(std_msgs::msg::Float64::SharedPtr msg);
  void onLidarSubscribed(sensor_msgs::msg::PointCloud::SharedPtr msg);
  void onMiddleLidarSubscribed(sensor_msgs::msg::PointCloud::SharedPtr msg);
  void onLowerLidarSubscribed(sensor_msgs::msg::PointCloud::SharedPtr msg);
  void onSonarSubscribed(std_msgs::msg::Float32MultiArray::SharedPtr msg);
  void onRsSonarSubscribed(sensor_msgs::msg::PointCloud::SharedPtr msg);
  /*service callback*/
  void serviceGetSlopeSetBool(const std::shared_ptr<rmw_request_id_t> header, 
                              const std::shared_ptr<std_srvs::srv::SetBool::Request> req, 
                              const std::shared_ptr<std_srvs::srv::SetBool::Response> res);
  void cvImage2ROSImage(const cv::Mat &src, sensor_msgs::msg::Image &dst);
  // void rsObstacle2MiyauchiObstacle(const ros2_rs_interfaces::msg::Obstacles &src, ros2_rs_miyauchi_interfaces::msg::ObstacleInfoArray &dst);
  void drawPoints(const LocalMap &points, cv::Mat &dst);
  // void drawMiyauchiImage(const ros2_rs_miyauchi_interfaces::msg::ObstacleInfoArray &src, cv::Mat &dst);
  
  rs::ObstacleDetector detector_;
  std::vector<rs::Obstacle> obstacles_;

  bool sonar_flag_ = false;
  bool slope_ = false;
  int count_  = 0;
  
  geometry_msgs::msg::Point obs_range_;
  std_msgs::msg::Float64 min_obs_;
  sensor_msgs::msg::PointCloud point_cloud_;
  sensor_msgs::msg::PointCloud middle_point_cloud_;
  sensor_msgs::msg::PointCloud lower_point_cloud_;
  sensor_msgs::msg::PointCloud rs_sonar_;
  std_msgs::msg::Float32MultiArray sonar_points_;

  std::string RESOURCE_DIRECTORY_NAME_;
  std::string INIT_FILE_NAME_;
  std::string OBS_RANGE_NAME_;
  std::string MIN_OBS_NAME_;
  std::string LiDAR_NAME_;
  std::string MIDDLE_LiDAR_NAME_;
  std::string LOWER_LiDAR_NAME_;
  bool SONAR_ACTIVE_;

  rclcpp::Subscription<geometry_msgs::msg::Point>::SharedPtr sub_obs_range_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr sub_min_obs_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud>::SharedPtr sub_lidar_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud>::SharedPtr sub_middle_lidar_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud>::SharedPtr sub_lower_lidar_;
  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr sub_sonar_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud>::SharedPtr sub_rs_sonar_;
  rclcpp::Publisher<ros2_rs_interfaces::msg::Obstacles>::SharedPtr pub_obstacles_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud>::SharedPtr pub_raw_points_;
  // rclcpp::Publisher<ros2_rs_miyauchi_interfaces::msg::ObstacleInfoArray>::SharedPtr pub_obstacles_miyauchi_;
  // rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_obs_img_miyauchi_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_obs_img_;

  /*service server*/
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr srv_slope_;

  std::mutex mutex_;
  std::mutex mutex_sonar_;
};

/*** コンストラクタ ***/
ROS2ObstacleDetector::ROS2ObstacleDetector(rclcpp::NodeOptions options) : Node("rs_obstacle_detector", options)
{

  using std::placeholders::_1;
  using std::placeholders::_2;
  using std::placeholders::_3;

  /*** パラメータ ***/
  RESOURCE_DIRECTORY_NAME_ = this->declare_parameter<std::string>("resource_directory_name", "");
  INIT_FILE_NAME_          = this->declare_parameter<std::string>("init_file_name", "");
  OBS_RANGE_NAME_          = this->declare_parameter<std::string>("obs_range_name", "");
  MIN_OBS_NAME_            = this->declare_parameter<std::string>("min_obs_name", "");
  LiDAR_NAME_              = this->declare_parameter<std::string>("LiDAR_name", "");
  MIDDLE_LiDAR_NAME_       = this->declare_parameter<std::string>("middle_LiDAR_name", "");
  LOWER_LiDAR_NAME_        = this->declare_parameter<std::string>("lower_LiDAR_name", "");
  SONAR_ACTIVE_            = this->declare_parameter<bool>("sonar_active", "true");

  /*** トピック ***/
  sub_obs_range_    = this->create_subscription<geometry_msgs::msg::Point>(OBS_RANGE_NAME_ + "/obs_range", 10,
                          std::bind(&ROS2ObstacleDetector::onObsRangeSubscribed, this, _1));
  sub_min_obs_      = this->create_subscription<std_msgs::msg::Float64>(MIN_OBS_NAME_ + "/min_obs", 10,
                          std::bind(&ROS2ObstacleDetector::onMinObsSubscribed, this, _1));
  // sub_lidar_        = this->create_subscription<sensor_msgs::msg::PointCloud>(LiDAR_NAME_ + "/near_points", 10,
  //                         std::bind(&ROS2ObstacleDetector::onLidarSubscribed, this, _1));
  sub_lidar_        = this->create_subscription<sensor_msgs::msg::PointCloud>(LiDAR_NAME_ + "/points_near", 10,
                          std::bind(&ROS2ObstacleDetector::onLidarSubscribed, this, _1));
  sub_middle_lidar_ = this->create_subscription<sensor_msgs::msg::PointCloud>(MIDDLE_LiDAR_NAME_ + "/points", 10,
                          std::bind(&ROS2ObstacleDetector::onMiddleLidarSubscribed, this, _1));
  sub_lower_lidar_  = this->create_subscription<sensor_msgs::msg::PointCloud>(LOWER_LiDAR_NAME_ + "/points", 10,
                          std::bind(&ROS2ObstacleDetector::onLowerLidarSubscribed, this, _1));
  sub_sonar_        = this->create_subscription<std_msgs::msg::Float32MultiArray>("/mercury_sonar/ranges", 10,
                          std::bind(&ROS2ObstacleDetector::onSonarSubscribed, this, _1));
  sub_rs_sonar_     = this->create_subscription<sensor_msgs::msg::PointCloud>("/rs_sonar_pc/sonar_pc", 10,
                          std::bind(&ROS2ObstacleDetector::onRsSonarSubscribed, this, _1));
  pub_obstacles_    = this->create_publisher<ros2_rs_interfaces::msg::Obstacles>("~/obstacles", 10);
  pub_raw_points_   = this->create_publisher<sensor_msgs::msg::PointCloud>("~/raw_points", 10);
  // pub_obstacles_miyauchi_ = this->create_publisher<ros2_rs_miyauchi_interfaces::msg::ObstacleInfoArray>("~/obstacles_miyauchi", 10);
  pub_obs_img_      = this->create_publisher<sensor_msgs::msg::Image>("~/obstacles_image", 10);
  // pub_obs_img_miyauchi_   = this->create_publisher<sensor_msgs::msg::Image>("~/obstacles_image_miyauchi", 10);
  srv_slope_ = this->create_service<std_srvs::srv::SetBool>("~/slope", std::bind(&ROS2ObstacleDetector::serviceGetSlopeSetBool, this, _1, _2, _3));
  RCLCPP_INFO(this->get_logger(), "Service server for '~/slope' initialized");
  /*** parameterからファイル名を取得 ***/
  std::string init_path;
  init_path = ament_index_cpp::get_package_share_directory("ros2_rs_obstacle_detector");
  init_path += "/" + RESOURCE_DIRECTORY_NAME_ + "/";
  init_path += INIT_FILE_NAME_;

  /*** ObstacleDetectorの設定ファイル読み込み ***/
  if(!detector_.init(init_path))
  {
    RCLCPP_ERROR(this->get_logger(), "Failed to load config file");
  }

  /*** 別スレッドで実行 ***/
  std::thread t1{&ROS2ObstacleDetector::execute, this};
  t1.detach();
}

/*** デストラクタ ***/
ROS2ObstacleDetector::~ROS2ObstacleDetector()
{

}

/****************************************************************
* 障害物判定をする範囲に関するコールバック関数
*****************************************************************/
void ROS2ObstacleDetector::onObsRangeSubscribed(const geometry_msgs::msg::Point::SharedPtr msg)
{
  std::lock_guard<std::mutex> lock(mutex_);
  obs_range_ = *msg;
  #if TEST
  detector_.RANGE_X_     = obs_range_.x;
  detector_.RANGE_Y_     = obs_range_.y;
  detector_.MAX_RANGE_Z_ = obs_range_.z;
  #endif
}

void ROS2ObstacleDetector::onMinObsSubscribed(const std_msgs::msg::Float64::SharedPtr msg)
{
  std::lock_guard<std::mutex> lock(mutex_);
  min_obs_ = *msg;
  #if TEST
  detector_.MIN_RANGE_Z_ = min_obs_.data;
  #endif
}

/****************************************************************
* LiDARに対してのコールバック関数
*****************************************************************/
void ROS2ObstacleDetector::onLidarSubscribed(const sensor_msgs::msg::PointCloud::SharedPtr msg)
{
  std::lock_guard<std::mutex> lock(mutex_);
  point_cloud_ = *msg;
}

void ROS2ObstacleDetector::onMiddleLidarSubscribed(const sensor_msgs::msg::PointCloud::SharedPtr msg)
{
  std::lock_guard<std::mutex> lock(mutex_);
  middle_point_cloud_ = *msg;
}

void ROS2ObstacleDetector::onLowerLidarSubscribed(const sensor_msgs::msg::PointCloud::SharedPtr msg)
{
  std::lock_guard<std::mutex> lock(mutex_);
  lower_point_cloud_ = *msg;
}

/*******************************************************************
* sonarセンサに対してのコールバック関数
********************************************************************/
void ROS2ObstacleDetector::onSonarSubscribed(const std_msgs::msg::Float32MultiArray::SharedPtr msg)
{
  if(SONAR_ACTIVE_)
  {
    std::lock_guard<std::mutex> lock(mutex_sonar_);
    sonar_points_ = *msg;
    sonar_flag_ = true;
  }
}

/***************************************************************************
* ryuseiの, ポイントクラウドを一定時間残すノードに対してのコールバック関数
****************************************************************************/
void ROS2ObstacleDetector::onRsSonarSubscribed(const sensor_msgs::msg::PointCloud::SharedPtr msg)
{
  std::lock_guard<std::mutex> lock(mutex_);
  rs_sonar_ = *msg;
}

/*** service ***/
void ROS2ObstacleDetector::serviceGetSlopeSetBool(const std::shared_ptr<rmw_request_id_t> header, 
                                                 const std::shared_ptr<std_srvs::srv::SetBool::Request> req, 
                                                 const std::shared_ptr<std_srvs::srv::SetBool::Response> res)
{
    // サービスが呼ばれたことをログに出力
    RCLCPP_INFO_STREAM(this->get_logger(), "serviceGetSlopeSetBool was called");
  /*** 坂道情報の受け取り ***/
  if(req->data == true) {
    slope_ = true;
    RCLCPP_INFO_STREAM(this -> get_logger(), "slope_ set to true");
  }
  if(req->data == false) {
    slope_ = false;
    RCLCPP_INFO_STREAM(this -> get_logger(), "slope_ set to false");
  }
  res->success = true;

     // デバッグ用ログ出力
    // RCLCPP_INFO(this->get_logger(), "Received slope data: %s", slope_ ? "true" : "false");
    RCLCPP_INFO(this->get_logger(), "Received slope data: %s", slope_);
     // req->data の内容をログに出力
    RCLCPP_INFO_STREAM(this->get_logger(), "Received slope data: " << (req->data ? "true" : "false"));
}

void ROS2ObstacleDetector::cvImage2ROSImage(const cv::Mat &src, sensor_msgs::msg::Image &dst)
{
  dst.height = src.rows;
  dst.width = src.cols;
  if(src.type() == CV_8UC1) dst.encoding = "mono8";
  else if(src.type() == CV_8UC3) dst.encoding = "bgr8";
  dst.step = (uint32_t)(src.step);
  size_t size = src.step * src.rows;
  dst.data.resize(size);
  memcpy(&dst.data[0], src.data, size);
  dst.header.frame_id = "camera";
  dst.header.stamp = this->now();
}

// void ROS2ObstacleDetector::rsObstacle2MiyauchiObstacle(const ros2_rs_interfaces::msg::Obstacles &src, ros2_rs_miyauchi_interfaces::msg::ObstacleInfoArray &dst)
// {
//   using ros2_rs_miyauchi_interfaces::msg::ObstacleInfo;
//   dst.data.clear();
//   for(int i = 0; i < src.rel.size(); i++){
//     ObstacleInfo obs;
//     obs.index = i;
//     if(src.rel[i].points.size() == 2){
//       obs.pose.position.x = (src.rel[i].points[1].x + src.rel[i].points[0].x) / 2;
//       obs.pose.position.y = (src.rel[i].points[1].y + src.rel[i].points[0].y) / 2;
//       obs.size.x = abs(src.rel[i].points[1].x - src.rel[i].points[0].x);
//       obs.size.y = abs(src.rel[i].points[1].y - src.rel[i].points[0].y);
//       dst.data.push_back(obs);
//     } else if(src.rel[i].points.size() == 4){
//     for(int j = 1; j < 4; j++){
//       if(src.rel[i].points[0].x != src.rel[i].points[j].x && src.rel[i].points[0].y != src.rel[i].points[j].y){
//         obs.pose.position.x = (src.rel[i].points[0].x + src.rel[i].points[j].x) / 2;
//         obs.pose.position.y = (src.rel[i].points[0].y + src.rel[i].points[j].y) / 2;
//         obs.size.x = abs(src.rel[i].points[0].x - src.rel[i].points[j].x);
//         obs.size.y = abs(src.rel[i].points[0].y - src.rel[i].points[j].y);
//         break;
//       }
//     }
//       dst.data.push_back(obs);
//     }
//   }
// }

void ROS2ObstacleDetector::drawPoints(const LocalMap &src, cv::Mat &dst)
{
  int sz = src.points.size();
  int cx = dst.cols / 2, cy = dst.rows / 2;
  for(int i = 0; i < sz; i++){
    int x = cx - src.points[i].y / DRAW_UNIT;
    int y = cy - src.points[i].x / DRAW_UNIT;
    if(x < 0 || y < 0 || x >= dst.cols || y >= dst.rows) continue;
    dst.at<cv::Vec3b>(y, x) = cv::Vec3b(255, 255, 255);
  }
}

// void ROS2ObstacleDetector::drawMiyauchiImage(const ros2_rs_miyauchi_interfaces::msg::ObstacleInfoArray &src, cv::Mat &dst)
// {
//   int sz = src.data.size();
//   int cx = dst.cols / 2;
//   int cy = dst.rows / 2;
//   for(int i = 0; i < sz; i++){
//     int ul_x = cx + (- src.data[i].pose.position.y - (src.data[i].size.y) / 2) / DRAW_UNIT;
//     int ul_y = cy + (- src.data[i].pose.position.x - (src.data[i].size.x) / 2) / DRAW_UNIT;
//     int br_x = cx + (- src.data[i].pose.position.y + (src.data[i].size.y) / 2) / DRAW_UNIT;
//     int br_y = cy + (- src.data[i].pose.position.x + (src.data[i].size.x) / 2) / DRAW_UNIT;
//     cv::rectangle(dst, cv::Rect(cv::Point(ul_x, ul_y), cv::Point(br_x, br_y)), cv::Scalar(127, 0, 255), 1);
//   }
// }

// void ROS2ObstacleDetector::callSlopeService(bool slope){
//   // サービスクライアントを作成
//   auto client = this->create_client<std_srvs::srv::SetBool>("/rs_obstacle_detector/slope");

//   // リクエストの作成
//   auto request = std::make_shared<std_srvs::srv::SetBool::Request>();
//   request->data = slope;

//   // サービスが利用可能か確認してリクエストを送信
//   if (client->wait_for_service(std::chrono::seconds(1))) {
//     auto result = client->async_send_request(request);
//     if (rclcpp::spin_until_future_complete(this->get_node_base_interface(), result) == rclcpp::FutureReturnCode::SUCCESS) {
//       RCLCPP_INFO(this->get_logger(), "Service called successfully");
//     } else {
//       RCLCPP_ERROR(this->get_logger(), "Failed to call service");
//     }
//   } else {
//     RCLCPP_ERROR(this->get_logger(), "Service not available");
//   }
// }

/***************************************
* 実行関数 
***************************************/
void ROS2ObstacleDetector::execute()
{
  sensor_msgs::msg::PointCloud point_cloud, middle_point_cloud, lower_point_cloud, rs_sonar;
  RCLCPP_INFO_STREAM(this->get_logger(), "check");
  cv::Point3f map_point;
  rs::LocalMap local_map, temp_local_map;

  while(1)
  {
    mutex_.lock();

    #if !TEST
    detector_.RANGE_X_     = obs_range_.x;
    detector_.RANGE_Y_     = obs_range_.y;
    detector_.MAX_RANGE_Z_ = obs_range_.z;
    detector_.MIN_RANGE_Z_ = min_obs_.data;
    #endif

    point_cloud        = point_cloud_;
    middle_point_cloud = middle_point_cloud_;
    lower_point_cloud  = lower_point_cloud_;
    rs_sonar           = rs_sonar_;

    mutex_.unlock();

    /*** vectorの大きさを確保 ***/
    int point_size, middle_size, low_size, rs_sonar_size;
    point_size    = point_cloud.points.size();
    middle_size   = middle_point_cloud.points.size();
    low_size      = lower_point_cloud.points.size();
    rs_sonar_size = rs_sonar.points.size();
    int temp_size = point_size + middle_size + low_size + rs_sonar_size + 4;
    temp_local_map.points.resize(temp_size);

    /*** PointCloud型をLocalMap型に移す ***/
    for(int i = 0; i < point_size; i++){
      // 追加したログ出力
          // RCLCPP_INFO_STREAM(this->get_logger(), "Point size: " << point_size);

      temp_local_map.points[i].x = point_cloud.points[i].x;
      temp_local_map.points[i].y = point_cloud.points[i].y;
      temp_local_map.points[i].z = point_cloud.points[i].z;
    }
    // RCLCPP_INFO_STREAM(this->get_logger(), "Accessing index: " << (i + point_size + middle_size));
    for(int i = 0; i < middle_size; i++){
    // RCLCPP_INFO_STREAM(this->get_logger(), "Point size: " << point_size << ", Middle size: " << middle_size);
      temp_local_map.points[i + point_size].x = middle_point_cloud.points[i].x;
      temp_local_map.points[i + point_size].y = middle_point_cloud.points[i].y;
      temp_local_map.points[i + point_size].z = 0.5;
    }
    for(int i = 0; i < low_size; i++){
    // RCLCPP_INFO_STREAM(this->get_logger(), "low size: " << low_size);
      /*** slope状態の時は下のLiDARを切る ***/
      if(!slope_){
        temp_local_map.points[i + point_size + middle_size].x = lower_point_cloud.points[i].x;
        temp_local_map.points[i + point_size + middle_size].y = lower_point_cloud.points[i].y;
        temp_local_map.points[i + point_size + middle_size].z = 0.3;
        // temp_local_map.points[i + point_size + middle_size].z = 0.1;
        // RCLCPP_INFO_STREAM(this->get_logger(), "USING LOWER!!!!!");
      } else {
        RCLCPP_INFO_STREAM(this->get_logger(), "OMIT LOWER!!!!!");
      }
    }
    for(int i = 0; i < rs_sonar_size; i++)
    {
      temp_local_map.points[i + point_size + middle_size + low_size].x = rs_sonar_.points[i].x;
      temp_local_map.points[i + point_size + middle_size + low_size].y = rs_sonar_.points[i].y;
      temp_local_map.points[i + point_size + middle_size + low_size].z = 0.3;
    }
    
    /*** sonar ***/
    mutex_sonar_.lock();
    if(sonar_flag_)
    {
      if(sonar_points_.data[2] < detector_.RANGE_Y_-0.3)
      {
        temp_local_map.points[temp_size-4].x = 0.1;
        temp_local_map.points[temp_size-4].y = (-1)*sonar_points_.data[2] - 0.3;
        temp_local_map.points[temp_size-4].z = 0.23;
        temp_local_map.points[temp_size-3].x = 0.0;
        temp_local_map.points[temp_size-3].y = (-1)*sonar_points_.data[2] - 0.3;
        temp_local_map.points[temp_size-3].z = 0.23;
      }
      if(sonar_points_.data[6] < detector_.RANGE_Y_-0.3)
      {
        temp_local_map.points[temp_size-2].x = 0.1;
        temp_local_map.points[temp_size-2].y = sonar_points_.data[6] + 0.3;
        temp_local_map.points[temp_size-2].z = 0.23;
        temp_local_map.points[temp_size-1].x = 0.0;
        temp_local_map.points[temp_size-1].y = sonar_points_.data[6] + 0.3;
        temp_local_map.points[temp_size-1].z = 0.23;
      }
    }
    mutex_sonar_.unlock();

    /*** 一時的なtempLocalMapをLocalMapに追加していく ***/
    int past_size = local_map.points.size();
    local_map.points.resize(past_size + temp_local_map.points.size());
    for(int i = 0, size = temp_local_map.points.size(); i < size; i++){
      local_map.points[past_size + i] = temp_local_map.points[i]; 
    }

    // point_cloud_.points.clear();
    // middle_point_cloud_.points.clear();
    // lower_point_cloud_.points.clear();

    // mutex_.unlock();
    if(count_ == 0)
    {
      // RCLCPP_INFO_STREAM(this->get_logger(), "localmappoint_SIZE: " << local_map.points.size() << " " << temp_local_map.points.size());

      /*** 障害物の検出 ***/
      local_map.pose.x       = 0.0;  // とりあえず両方相対
      local_map.pose.y       = 0.0;
      local_map.pose.yaw     = 0.0;
      
      // detector_.RANGE_X_     = obs_range_.x;
      // detector_.RANGE_Y_     = obs_range_.y;
      // detector_.MAX_RANGE_Z_ = obs_range_.z;
      // detector_.MIN_RANGE_Z_ = min_obs_.data;
      detector_.visualizeLocalMap(local_map);
      detector_.detect(local_map.pose, obstacles_);
      // cv::namedWindow("rosobs");
      // cv::imshow("rosobs", detector_.img_);
      // cv::waitKey(10);

      /*** publish obs_img ***/
      // cv::Mat cv_img;
      // auto ros_img = std::make_unique<sensor_msgs::msg::Image>();
      // cv_img = detector_.img_;
      // cvImage2ROSImage(cv_img, *ros_img);
      // pub_obs_img_->publish(std::move(ros_img));

      // RCLCPP_INFO_STREAM(this->get_logger(), "obstacles_SIZE: " << obstacles_.size());

      geometry_msgs::msg::Point32 obstacle_point;
      geometry_msgs::msg::Polygon obstacle_points;
      sensor_msgs::msg::PointCloud raw_points;
      ros2_rs_interfaces::msg::Obstacles obs_msg;
      // ros2_rs_miyauchi_interfaces::msg::ObstacleInfoArray obs_miyauchi_msg;
      raw_points.points.resize(local_map.points.size());
      for (int i = 0,raw_points_size = raw_points.points.size(); i < raw_points_size; i++){
        raw_points.points[i].x = local_map.points[i].x;
        raw_points.points[i].y = local_map.points[i].y;
        raw_points.points[i].z = local_map.points[i].z;
      }
      /*** 独自メッセージ型ros2_rs_interfaces::msg::Obstaclesに移す ***/
      for(int i = 0; i < obstacles_.size(); i++)
      {
        if(obstacles_[i].absolute_points.size() == 2)  // 直線障害物
        {
          for(int j = 0; j < 2; j++){
            obstacle_point.x = obstacles_[i].absolute_points[j].x;
            obstacle_point.y = obstacles_[i].absolute_points[j].y;
            obstacle_points.points.push_back(obstacle_point);
          }
          obs_msg.abs.push_back(obstacle_points);
          obstacle_points.points.clear();

          for(int j = 0; j < 2; j++){
            obstacle_point.x = obstacles_[i].relative_points[j].x;
            obstacle_point.y = obstacles_[i].relative_points[j].y;
            obstacle_points.points.push_back(obstacle_point);
          }
          obs_msg.rel.push_back(obstacle_points);
          obstacle_points.points.clear();
        }

        if(obstacles_[i].absolute_points.size() == 4)  // 矩形障害物
        {
          for(int j = 0; j < 4; j++){
            obstacle_point.x = obstacles_[i].absolute_points[j].x;
            obstacle_point.y = obstacles_[i].absolute_points[j].y;
            obstacle_points.points.push_back(obstacle_point);
          }
          obs_msg.abs.push_back(obstacle_points);
          obstacle_points.points.clear();

          for(int j = 0; j < 4; j++){
            obstacle_point.x = obstacles_[i].relative_points[j].x;
            obstacle_point.y = obstacles_[i].relative_points[j].y;
            obstacle_points.points.push_back(obstacle_point);
          }
          obs_msg.rel.push_back(obstacle_points);
          obstacle_points.points.clear();
        }
      }
      /*** 障害物の型を変換(added on 22/10/28)***/
      // cv::Mat miyauchi_img(cv_img.size(), CV_8UC3, cv::Scalar(.0, .0, .0));
      // rsObstacle2MiyauchiObstacle(obs_msg, obs_miyauchi_msg);
      // drawPoints(local_map, miyauchi_img);
      // drawMiyauchiImage(obs_miyauchi_msg, miyauchi_img);
      // auto ros_img_miyauchi = std::make_unique<sensor_msgs::msg::Image>();      
      // // cv::imshow("obstacle_detector", miyauchi_img);
      // // cv::waitKey(1);
      // cvImage2ROSImage(miyauchi_img, *ros_img_miyauchi);
      // pub_obs_img_miyauchi_->publish(std::move(ros_img_miyauchi));
      /*** 障害物をパブリッシュ ***/
      pub_raw_points_->publish(raw_points);
      pub_obstacles_->publish(obs_msg);
      // pub_obstacles_miyauchi_->publish(obs_miyauchi_msg);
      count_ = 0;
      local_map.points.clear();
      obstacles_.clear();
    }
    else
    {
      count_++;
    }

    /*** ループ待機 ***/
    rclcpp::WallRate loop_rate(50ms);
    loop_rate.sleep();
  }
}

}  // project_ryusei

/*** PotentialAngleクラスをコンポーネントとして登録 ***/
#include <rclcpp_components/register_node_macro.hpp>
RCLCPP_COMPONENTS_REGISTER_NODE(project_ryusei::ROS2ObstacleDetector)
