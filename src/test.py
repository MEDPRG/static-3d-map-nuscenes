from nuscenes.nuscenes import NuScenes

nusc = NuScenes(
    version="v1.0-mini",
    dataroot=r"C:\Users\Mohammed El Amine\OneDrive - Eotvos Lorand Tudomanyegyetem Informatikai Kar\Desktop\Data_Moving_Filtring\data\v1.0-mini",
    verbose=True
)

for i, s in enumerate(nusc.scene):
    log = nusc.get("log", s["log_token"])
    print(i, s["name"], "| location:", log["location"])
