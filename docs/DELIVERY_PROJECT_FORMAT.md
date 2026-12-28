# Project delivery route

Studio Play and G-VISION Player load `assets/delivery.json` when starting a project with a delivery route. The file is UTF-8 JSON limited to 4 KiB. Unknown fields and invalid numeric values are rejected.

```json
{
  "pickup_position": [0.0, 0.55, 0.0],
  "delivery_position": [100.0, 0.55, 100.0],
  "pickup_radius_m": 2.5,
  "delivery_radius_m": 3.0,
  "cargo_mass_kg": 24.0,
  "cargo_mount_position": [0.0, 0.35, -0.15],
  "time_limit_ticks": 76800,
  "time_score_per_tick": 1,
  "integrity_score_per_percent": 25
}
```

Positions and mount offsets use world meters. In Studio, choose **Delivery…** to edit and validate this route; standalone Player reads the same project file. The player presses the configured interact key in Studio or Space in Player near point A to pick up the cargo, then uses the same key near point B to deliver it. The shared fixed-tick runtime tracks elapsed ticks and cargo integrity and reports score after delivery. **Save Delivery** writes bounded progress to `saves/delivery.gvsave`; Play loads it when present. The save stores phase, elapsed ticks and cargo integrity.
