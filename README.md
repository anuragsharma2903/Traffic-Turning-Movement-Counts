# Traffic Turning-Movement Counts (TMC) from CCTV

An automated, vision-based pipeline that replaces manual traffic enumeration at
intersections. It uses existing CCTV footage, **YOLOv8** for vehicle detection,
and **DeepSORT** for multi-object tracking. It outputs standard 15-minute
turning-movement counts (e.g. *South → East, right turn, 42 cars*).

```
CCTV video ──► YOLOv8 detection ──► DeepSORT tracking ──► zone-based movement
               (cars, 2W, bus,      (stable ID per        logic (entry arm →
                truck, bicycle)      vehicle)              exit arm, L/T/R/U)
                                                                  │
          manual enumerator CSV ──► evaluation  ◄── 15-min TMC table (CSV)
                                   (% agreement, GEH, MAE)
