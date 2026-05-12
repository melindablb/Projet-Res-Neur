var YEAR       = 2021;
var START_DATE = ee.Date.fromYMD(YEAR, 1, 1);
var N_STEPS    = 36;
var STEP_DAYS  = 10;
var SCALE      = 10;

var BANDS       = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'];
var BAND_LABELS = ['Blue','Green','Red','RE1','RE2','RE3','NIR','RE4','SWIR1','SWIR2'];

var states     = ee.FeatureCollection('TIGER/2018/States');
var arkansas   = states.filter(ee.Filter.eq('NAME', 'Arkansas')).first().geometry();
var california = states.filter(ee.Filter.eq('NAME', 'California')).first().geometry();

var arkPts = ee.FeatureCollection('users/kouchihayoub17/Ark_Pts_2021_Final10k');
var calPts = ee.FeatureCollection('users/kouchihayoub17/Cal_Pts_2021_Final10k');

function maskS2Clouds(image) {
  var scl  = image.select('SCL');
  var mask = scl.neq(3).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10));
  return image.updateMask(mask)
              .select(BANDS)
              .divide(10000)
              .toFloat()
              .copyProperties(image, ['system:time_start']);
}

var endDate  = START_DATE.advance(N_STEPS * STEP_DAYS, 'day');
var s2Global = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                 .filterDate(START_DATE, endDate)
                 .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 90))
                 .map(maskS2Clouds);

function extractChunk(aoi, samplePts, stepStart, stepEnd) {
  var s2AOI       = s2Global.filterBounds(aoi);
  var stepIndices = ee.List.sequence(stepStart, stepEnd);

  var stepImages = stepIndices.map(function (stepIdx) {
    stepIdx = ee.Number(stepIdx);
    var t0 = START_DATE.advance(stepIdx.multiply(STEP_DAYS), 'day');
    var t1 = t0.advance(STEP_DAYS, 'day');

    var median   = s2AOI.filterDate(t0, t1).median();
    var valid    = median.select('B2').mask().unmask(0).rename('valid');

    var spectral = median.unmask(0).rename(BANDS);

    var stepImg = spectral.addBands(valid).toFloat();

    var sfx      = ee.String('t').cat(stepIdx.add(1).format('%02d'));
    var newNames = ee.List(BAND_LABELS).add('valid').map(function (lbl) {
      return ee.String(lbl).cat('_').cat(sfx);
    });
    return stepImg.rename(newNames);
  });

  var stacked = ee.ImageCollection.fromImages(stepImages).toBands();
  var newNamesCleaned = stacked.bandNames().map(function (name) {
    return ee.String(name).replace('^[^_]+_', '');
  });
  stacked = stacked.rename(newNamesCleaned);

  var bulletproofS2 = stacked.unmask(0);

  return bulletproofS2.sampleRegions({
    collection : samplePts,
    scale      : SCALE,
    tileScale  : 16,
    geometries : true
  });
}

print('Extracting Sentinel-2 36 x 10-day composites in 3 chunks per state...');
var arkChunk1 = extractChunk(arkansas,   arkPts,  0, 11);
var arkChunk2 = extractChunk(arkansas,   arkPts, 12, 23);
var arkChunk3 = extractChunk(arkansas,   arkPts, 24, 35);

var calChunk1 = extractChunk(california, calPts,  0, 11);
var calChunk2 = extractChunk(california, calPts, 12, 23);
var calChunk3 = extractChunk(california, calPts, 24, 35);

Export.table.toDrive({collection: arkChunk1,
  description: 'MCTNet_Arkansas_2021_t01_t12_Final10k',
  folder: 'MCTNet_CropMapping', fileFormat: 'CSV'});
Export.table.toDrive({collection: arkChunk2,
  description: 'MCTNet_Arkansas_2021_t13_t24_Final10k',
  folder: 'MCTNet_CropMapping', fileFormat: 'CSV'});
Export.table.toDrive({collection: arkChunk3,
  description: 'MCTNet_Arkansas_2021_t25_t36_Final10k',
  folder: 'MCTNet_CropMapping', fileFormat: 'CSV'});

Export.table.toDrive({collection: calChunk1,
  description: 'MCTNet_California_2021_t01_t12_Final10k',
  folder: 'MCTNet_CropMapping', fileFormat: 'CSV'});
Export.table.toDrive({collection: calChunk2,
  description: 'MCTNet_California_2021_t13_t24_Final10k',
  folder: 'MCTNet_CropMapping', fileFormat: 'CSV'});
Export.table.toDrive({collection: calChunk3,
  description: 'MCTNet_California_2021_t25_t36_Final10k',
  folder: 'MCTNet_CropMapping', fileFormat: 'CSV'});
