"""从单条录像建 ORB 地图、重定位并融合 IMU。

场景后端使用 reconstruct.reconstruct_prepared()，独立录像入口使用 workflow.run_batch()。
两条入口共用 attempts.run_attempts()。
"""
