import great_expectations as gx
import pandas as pd

class DataValidator:
    def __init__(self, data_path: str):
        self.context = gx.get_context(mode="ephemeral")
        self.data_path = data_path
        
    def validate(self):
        """Validate the dataset using GX."""
        print(f"Validating dataset at {self.data_path} with Great Expectations...")
        
        datasource = self.context.data_sources.add_pandas("pandas")
        asset = datasource.add_parquet_asset(name="synthetic_data", path=self.data_path)
        batch_request = asset.build_batch_request()
        
        suite = gx.ExpectationSuite(name="ner_suite")
        self.context.suites.add(suite)
        
        validator = self.context.get_validator(
            batch_request=batch_request,
            expectation_suite_name="ner_suite"
        )
        
        res1 = validator.expect_column_to_exist("text")
        res2 = validator.expect_column_to_exist("spans")
        res3 = validator.expect_table_row_count_to_be_between(min_value=1)
        
        if not (res1.success and res2.success and res3.success):
            raise ValueError("Great Expectations validation failed.")
            
        print("Great Expectations validation passed successfully!")
        return True
