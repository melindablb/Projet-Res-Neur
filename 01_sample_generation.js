var TARGET_SAMPLES = 10000;
var OVERSAMPLE     = 12000;
var RANDOM_SEED    = 67;

var states     = ee.FeatureCollection('TIGER/2018/States');
var arkansas   = states.filter(ee.Filter.eq('NAME', 'Arkansas')).first().geometry();
var california = states.filter(ee.Filter.eq('NAME', 'California')).first().geometry();

var climateImg = ee.Image('users/kouchihayoub17/Climate_108Band_2021');

var elevation  = ee.Image('USGS/3DEP/10m').select('elevation');
var landforms  = ee.Image('CSP/ERGo/1_0/Global/ALOS_landforms').select('constant');
var soilPh     = ee.Image('OpenLandMap/SOL/SOL_PH-H2O_USDA-4C1A2A_M/v02').select('b0');
var soilOc     = ee.Image('OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02').select('b0');
var soilTex    = ee.Image('OpenLandMap/SOL/SOL_TEXTURE-CLASS_USDA-TT_M/v02').select('b0');

var fullEnvImage = ee.Image.cat([elevation, landforms, soilPh, soilOc, soilTex,
                                  climateImg]);

var strictEnvMask = fullEnvImage.mask().reduce(ee.Reducer.min()).eq(1);

var worldcover   = ee.ImageCollection('ESA/WorldCover/v200').first();
var croplandMask = worldcover.eq(40);

var cdl2021 = ee.ImageCollection('USDA/NASS/CDL')
                .filter(ee.Filter.calendarRange(2021, 2021, 'year'))
                .first();
var cdlCrop = cdl2021.select('cropland');
var conf95  = cdl2021.select('confidence').gte(95);

var ARK_FROM = [5, 3, 1, 2],         ARK_TO = [0, 1, 2, 3], ARK_OTHER = 4;
var CAL_FROM = [69, 3, 36, 75, 204], CAL_TO = [0, 1, 2, 3, 4], CAL_OTHER = 5;

function sampleLocations(aoi, cdlFrom, cdlTo, otherClass) {

  var label = cdlCrop.remap(cdlFrom, cdlTo, otherClass).rename('label');

  var validAreaMask = conf95.and(croplandMask).and(strictEnvMask);
  label = label.updateMask(validAreaMask).toByte();

  var dummy    = ee.Image.constant(1).rename('dummy').updateMask(label.mask());
  var toSample = label.addBands(dummy);

  var pts = toSample.stratifiedSample({
    numPoints  : OVERSAMPLE,
    classBand  : 'dummy',
    region     : aoi,
    scale      : 30,
    seed       : RANDOM_SEED,
    geometries : true,
    dropNulls  : true
  });

  var exactPts = pts.randomColumn('rand', RANDOM_SEED).sort('rand')
                    .limit(TARGET_SAMPLES);

  return exactPts.map(function (f) { return f.set('sample_id', f.id()); });
}

print('Generating exactly 10,000 stratified points per state...');
var arkPts = sampleLocations(arkansas,   ARK_FROM, ARK_TO, ARK_OTHER);
var calPts = sampleLocations(california, CAL_FROM, CAL_TO, CAL_OTHER);

Export.table.toAsset({
  collection : arkPts,
  description: 'Export_Ark_Pts_Final10k',
  assetId    : 'users/kouchihayoub17/Ark_Pts_2021_Final10k'
});

Export.table.toAsset({
  collection : calPts,
  description: 'Export_Cal_Pts_Final10k',
  assetId    : 'users/kouchihayoub17/Cal_Pts_2021_Final10k'
});
